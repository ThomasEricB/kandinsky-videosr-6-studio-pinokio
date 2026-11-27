"""Pinokio entry point: the official Space UI, plus memory profiles, saved results and batch mode.

start.js runs this from the cloned Space folder (`app/`), so the Space's own `sr_demo` UI
package, `assets/` and `examples/` are used as they are, without edits. The Space itself only
runs on a 96 GB ZeroGPU slot: its `sr_demo.gpu` (the ZeroGPU worker) and `sr_demo.zero_gpu`
(CUDA-emulation patches) are replaced here, before the UI imports them, by `loader.VideoSR`,
which picks the device and memory profile.
"""

from __future__ import annotations

import contextlib
import functools
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

APP_DIR = Path.cwd()
sys.path.insert(0, str(APP_DIR))
sys.path.insert(1, str(Path(__file__).resolve().parent))

import gradio as gr  # noqa: E402
import torch  # noqa: E402

import loader  # noqa: E402

DIALOG = Path(__file__).resolve().parent / "dialog.py"
_last_folder: Path | None = None


# --------------------------------------------------------------------------- the Space's UI


def _stub_zero_gpu_modules() -> None:
    """Stand-ins for the two ZeroGPU-only modules the Space's UI imports.

    sr_demo.zero_gpu patches CUDA emulation and imports `spaces`; sr_demo.gpu is the
    ZeroGPU worker function. The UI looks `upscale_on_gpu` up at call time, so it is set
    on sr_demo.ui after import (see main).
    """
    zero_gpu = types.ModuleType("sr_demo.zero_gpu")
    zero_gpu.device_pin_suppressed = contextlib.nullcontext
    zero_gpu.apply_startup_patches = lambda *args, **kwargs: []
    sys.modules["sr_demo.zero_gpu"] = zero_gpu
    gpu = types.ModuleType("sr_demo.gpu")
    gpu.upscale_on_gpu = None
    sys.modules["sr_demo.gpu"] = gpu


class EngineState:
    """What the Space's status pill reads: `state` and `error`."""

    def __init__(self) -> None:
        self.state = "ready"
        self.error: str | None = None


def peak_memory_gib(device: torch.device) -> float:
    try:
        if device.type == "cuda":
            return torch.cuda.max_memory_allocated(device) / loader.GB
        if device.type == "xpu":
            return torch.xpu.max_memory_allocated(device) / loader.GB
        if device.type == "mps":
            return torch.mps.driver_allocated_memory() / loader.GB
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def reset_peak(device: torch.device) -> None:
    with contextlib.suppress(Exception):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        elif device.type == "xpu":
            torch.xpu.reset_peak_memory_stats(device)


def result_name(source: Path, scale: float, seed: int) -> str:
    return f"{source.stem}_x{scale:g}_s{seed}.mp4"


def process_file(sr: loader.VideoSR, source: Path, target: Path, scale: float, seed: int, overlap: float,
                 delivery: str, progress=None) -> dict:
    """Upscale one video file to `target`. Returns what the Space's result panel shows."""
    from kandinsky_sr.pipeline.output_resize import resize_to_target, resolve_target_hw
    from sr_demo.media import comparison_pair

    started = time.perf_counter()
    video, fps, source_frames, truncated = loader.read_clip(source)
    height, width = video.shape[-2:]
    loader.log(f"▶ {source.name}: {width}×{height}, {video.shape[0]} frames at {fps} fps, ×{scale:g}, seed {seed}")
    reset_peak(sr.device)
    frames = sr.upscale(video, scale, seed=seed, overlap=overlap, progress=progress)
    target_hw = resolve_target_hw(delivery if delivery and delivery != "none" else None, tuple(frames.shape[-2:]))
    if target_hw is not None:
        frames = resize_to_target(frames, target_hw)
    loader.save_clip(frames, target, fps, source)
    seconds = time.perf_counter() - started
    loader.log(f"✔ Saved {target} ({frames.shape[3]}×{frames.shape[2]}, {seconds:.0f} s)")
    return {
        "output_path": target,
        "input_hw": (int(height), int(width)),
        "output_hw": (int(frames.shape[2]), int(frames.shape[3])),
        "source_frames": source_frames,
        "frames": int(frames.shape[1]),
        "fps": fps,
        "seconds": seconds,
        "truncated": truncated,
        "peak_memory_gib": peak_memory_gib(sr.device),
        "comparison": comparison_pair(video, frames),
    }


def make_upscale(sr: loader.VideoSR, settings: loader.Settings):
    """The function the Space's "Upscale" button calls, in place of its ZeroGPU worker."""
    from sr_demo.engine import SRResult

    def upscale_local(video, scale, seed, overlap, target, progress: gr.Progress = gr.Progress()) -> SRResult:  # noqa: B008
        if not video:
            raise gr.Error("Upload a video first.", print_exception=False)
        scale = float(scale)
        seed = int(seed or 0)

        def report(phase: str, done: int, total: int) -> None:
            if phase == "encode":
                progress(0, desc="Encoding the clip")
            else:
                progress((done, total), desc=f"Super-resolving tile {done} of {total}", unit="tiles")

        source = Path(video)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = loader.unique(settings.output_dir / f"{stamp}_{result_name(source, scale, seed)}")
        try:
            return SRResult(**process_file(sr, source, path, scale, seed, float(overlap), target, report))
        except loader.OutOfMemory as error:
            loader.log(f"✖ Failed - {error}")
            raise gr.Error(str(error), print_exception=False) from error

    return upscale_local


def log_failures(blocks: gr.Blocks) -> None:
    """Print failures of the Space's events (e.g. "Upload a video first.") to the terminal.

    Gradio would print its own traceback, ending in "gradio.exceptions.Error: ...", which is
    the text Pinokio stops a shell on. So each failure is logged once, cleanly, and Gradio's
    printout is switched off. Unexpected exceptions keep their traceback, reworded by
    loader.log.
    """
    for block_fn in blocks.fns.values():
        original = block_fn.fn
        if original is None:
            continue

        @functools.wraps(original)
        def wrapped(*args, original=original, **kwargs):
            try:
                return original(*args, **kwargs)
            except gr.Error as error:
                loader.log(f"✖ Failed - {loader.describe_error(error)}")
                error.print_exception = False
                raise
            except Exception as error:
                loader.log(f"✖ Failed - {loader.describe_error(error)}")
                loader.log(traceback.format_exc().rstrip())
                raise gr.Error(loader.describe_error(error), print_exception=False) from error

        block_fn.fn = wrapped


# --------------------------------------------------------------------------- batch


def _start_folder() -> Path:
    if _last_folder and _last_folder.is_dir():
        return _last_folder
    videos = Path.home() / "Videos"
    return videos if videos.is_dir() else Path.home()


def native_pick(kind: str) -> list[str]:
    """Show the operating system's own file dialog (see dialog.py) and return the picked paths.

    It runs in a subprocess so a dialog problem can't take the server down. The dialog
    appears on the machine running the app, which is the same machine as the browser in
    normal Pinokio use.
    """
    global _last_folder
    title = "Choose a folder of videos" if kind == "folder" else "Choose videos"
    try:
        result = subprocess.run([sys.executable, str(DIALOG), kind, title, str(_start_folder())],
                                capture_output=True, text=True, timeout=1900)
    except (OSError, subprocess.SubprocessError) as error:
        loader.log(f"✖ File dialog failed - {loader.describe_error(error)}")
        raise gr.Error(f"The file dialog failed: {error}", print_exception=False) from error
    for line in result.stderr.strip().splitlines()[-5:]:
        loader.log(f"  dialog: {line}")
    if result.returncode == 3:
        loader.log("✖ No native file dialog available on this system")
        raise gr.Error("No file dialog is available on this system. Type or paste the paths instead.",
                       print_exception=False)
    if result.returncode != 0:
        raise gr.Error("The file dialog failed; see the terminal. You can type or paste paths instead.",
                       print_exception=False)
    paths = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if paths:
        first = Path(paths[0])
        _last_folder = first.parent if kind == "folder" or first.is_file() else first
        loader.log(f"Picked {len(paths)} {'folder' if kind == 'folder' else 'file'}{'s' if len(paths) != 1 else ''}: "
                   + ", ".join(paths[:3]) + (" …" if len(paths) > 3 else ""))
    return paths




def is_result(path: Path) -> bool:
    import re

    return path.suffix.lower() == ".mp4" and re.search(r"_x(2|2\.25|4)_s\d+$", path.stem) is not None


def plan_batch(sources, output_root: Path, scale: float, seed: int,
               recursive: bool = False) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Turn picked folders and files into (source video, result path) pairs.

    A folder's videos go to `output_root/<folder name>/` (keeping the subfolder layout when
    `recursive`); single files go straight into `output_root`. When scanning a folder, the
    output folder and earlier results of this app are left out, so results are never
    upscaled again. Files picked one by one are always used.
    """
    pairs: list[tuple[Path, Path]] = []
    problems: list[str] = []
    taken: set[Path] = set()
    out = output_root.resolve()

    def add(source: Path, target: Path) -> None:
        n = 2
        while target in taken:
            target = target.with_name(f"{source.stem}-{n}_x{scale:g}_s{seed}.mp4")
            n += 1
        taken.add(target)
        pairs.append((source, target))

    for raw in sources:
        text = str(raw).strip()
        if not text:
            continue
        path = Path(text).expanduser()
        if path.is_dir():
            candidates = path.rglob("*") if recursive else path.iterdir()
            found = sorted(p for p in candidates if p.is_file() and p.suffix.lower() in loader.VIDEO_SUFFIXES)
            videos = [p for p in found if not is_result(p) and not p.resolve().is_relative_to(out)]
            if len(videos) < len(found):
                problems.append(f"skipped {len(found) - len(videos)} earlier result(s) of this app in {path}")
            if not videos:
                problems.append(f"no videos to upscale in {path}")
            for video in videos:
                relative = video.relative_to(path)
                add(video, output_root / path.name / relative.parent / result_name(relative, scale, seed))
        elif path.is_file() and path.suffix.lower() in loader.VIDEO_SUFFIXES:
            add(path, output_root / result_name(path, scale, seed))
        elif path.is_file():
            problems.append(f"not a video: {path}")
        else:
            problems.append(f"not found: {path}")
    return pairs, problems


def batch_tab(sr: loader.VideoSR, settings: loader.Settings) -> None:
    from sr_demo.ui import SCALE_CHOICES, TARGET_CHOICES

    default_out = settings.output_dir / "batch"
    gr.Markdown(
        "Upscale many videos with the models that are already loaded. Pick **folders** and/or **files** "
        "on this computer, or drop videos in the upload box. Only the videos directly in a folder are "
        "used unless you tick *Include subfolders of added folders*. Each clip is resampled to 24 fps and "
        "cut to its first 15 s (the model's limit); the source audio is kept."
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="card"):
            paths = gr.Textbox(label="Folders and files on this computer", lines=4, max_lines=12,
                               placeholder="Use the buttons below, or paste paths here, one per line.")
            with gr.Row():
                add_folder = gr.Button("📁 Add folder…", size="sm")
                add_files = gr.Button("🎞️ Add files…", size="sm")
                clear = gr.Button("Clear", size="sm")
            files = gr.File(label="…or drop videos here", file_count="multiple", file_types=["video"])
            subfolders = gr.Checkbox(
                label="Include subfolders of added folders", value=False,
                info="Only affects folders: also upscale the videos in the folders inside them, keeping that "
                     "layout in the output folder. Single files and dropped videos are always upscaled.")
            scale = gr.Radio(SCALE_CHOICES, value="2", label="Upscale factor")
            with gr.Accordion("Advanced settings", open=False):
                seed = gr.Number(value=42, label="Seed", precision=0, minimum=0)
                overlap = gr.Slider(0.0, 0.5, value=0.20, step=0.05, label="Tile overlap",
                                    info="Fraction of the tile size")
                target = gr.Dropdown(TARGET_CHOICES, value="none", label="Downscale the result to")
            output = gr.Textbox(label="Output folder", value=str(default_out))
            overwrite = gr.Checkbox(label="Overwrite results that already exist", value=False)
            with gr.Row():
                run = gr.Button("✨ Upscale all", variant="primary")
                stop = gr.Button("Stop", variant="stop")
        with gr.Column(scale=7, elem_classes="card"):
            log = gr.Markdown()
            gallery = gr.Gallery(label="Results", columns=3, height="auto")

    def append(kind: str, current: str) -> str:
        listed = [line for line in (current or "").splitlines() if line.strip()]
        listed += [p for p in native_pick(kind) if p not in listed]
        return "\n".join(listed)

    add_folder.click(lambda current: append("folder", current), paths, paths,
                     queue=False, api_visibility="private")
    add_files.click(lambda current: append("files", current), paths, paths,
                    queue=False, api_visibility="private")
    clear.click(lambda: ("", None), None, [paths, files], queue=False, api_visibility="private")

    def go(uploaded, paths_text, scale_value, seed_value, overlap_value, target_value, output_text,
           overwrite_value, subfolders_value=False, progress: gr.Progress = gr.Progress()):  # noqa: B008
        scale_value, seed_value = float(scale_value), int(seed_value or 0)
        out_root = Path((output_text or "").strip() or default_out).expanduser()
        sources = (paths_text or "").splitlines()
        sources += [item if isinstance(item, str) else item.name for item in uploaded or []]
        pairs, problems = plan_batch(sources, out_root, scale_value, seed_value, recursive=bool(subfolders_value))
        for problem in problems:
            loader.log(f"⚠ Batch: {problem}")
        if not pairs:
            message = "Add a folder or some videos first." + (f" ({'; '.join(problems)})" if problems else "")
            loader.log(f"✖ Batch not started - {message}")
            raise gr.Error(message, print_exception=False)
        loader.log(f"■ Batch: {len(pairs)} video(s), ×{scale_value:g}, seed {seed_value} → {out_root}")

        lines = [f"**{len(pairs)} video(s)** → `{out_root}`", ""]
        lines += [f"- ⚠️ {problem}" for problem in problems]
        # Gradio only serves files from allowed_paths, so previews work inside the outputs folder.
        previewable = out_root.resolve().is_relative_to(settings.output_dir)
        if not previewable:
            lines.insert(1, "_Previews are shown only for output folders inside the app's outputs folder._")
        done: list[str] = []
        counts = {"written": 0, "skipped": 0, "failed": 0}
        started = time.perf_counter()
        yield "\n".join(lines), done
        for number, (source, target_path) in enumerate(pairs, start=1):
            loader.log(f"[{number}/{len(pairs)}] {source}")
            if target_path.exists() and not overwrite_value:
                counts["skipped"] += 1
                loader.log(f"↷ Skipped, result exists: {target_path}")
                lines.append(f"- `{source.name}`: skipped (exists)")
                yield "\n".join(lines), done[-24:]
                continue

            def report(phase: str, tile: int, tiles: int, number=number) -> None:
                fraction = 0 if phase == "encode" else tile / tiles
                progress((number - 1 + fraction) / len(pairs), desc=f"Video {number} of {len(pairs)}")

            try:
                result = process_file(sr, source, target_path, scale_value, seed_value, float(overlap_value),
                                      target_value, report)
                counts["written"] += 1
                (out_w, out_h) = result["output_hw"][::-1]
                lines.append(f"- `{source.name}`: {out_w}×{out_h}, {result['frames']} frames, "
                             f"{result['seconds']:.0f} s")
                if previewable:
                    done.append(str(target_path))
            except loader.OutOfMemory as error:
                loader.log(f"✖ Failed - {error}")
                lines.append(f"- `{source.name}`: ❌ {error}")
                yield "\n".join(lines), done[-24:]
                raise gr.Error(str(error), print_exception=False) from error  # every next video would fail too
            except Exception as error:  # noqa: BLE001 - one bad file must not stop the batch
                counts["failed"] += 1
                loader.log(f"✖ Failed - {source}: {loader.describe_error(error)}")
                lines.append(f"- `{source.name}`: failed: {loader.describe_error(error)}")
            yield "\n".join(lines), done[-24:]
        seconds = time.perf_counter() - started
        lines += ["", f"Finished in {seconds / 60:.1f} min."]
        loader.log(f"■ Batch done: {counts['written']} written, {counts['skipped']} skipped, "
                   f"{counts['failed']} failed, in {seconds / 60:.1f} min → {out_root}")
        yield "\n".join(lines), done[-24:]

    event = run.click(
        go, [files, paths, scale, seed, overlap, target, output, overwrite, subfolders], [log, gallery],
        api_name="batch",
    )
    stop.click(None, cancels=[event], queue=False, api_visibility="private")


def system_md(report: loader.LoadReport, settings: loader.Settings) -> str:
    rows = "\n".join(f"- {line}" for line in report.lines())
    return f"""### This machine
{rows}
- Saved results: `{settings.output_dir}`

### Changing the setup
Pick another profile from **Start with memory profile** in Pinokio's menu, or edit the
`VSR_*` settings in Pinokio's **Configure** tab (the launcher's `ENVIRONMENT` file), then
restart. Profiles: `full` (all models on the GPU), `low` (one model on the GPU at a time),
`minimum` (weights streamed from system RAM, KVAE decoded in strips), `cpu`.

### Time
The model works on 768×512 output tiles of the whole clip (up to 15 s at 24 fps): a 768×512
source has 9 tiles at ×2 and 25 at ×4. Time grows with the number of tiles and frames.
"""


# --------------------------------------------------------------------------- main


def main() -> None:
    settings = loader.Settings()
    sr, report = loader.load(settings)
    settings.output_dir.mkdir(parents=True, exist_ok=True)

    _stub_zero_gpu_modules()
    from sr_demo import ui  # the Space's UI, unchanged
    from sr_demo.settings import DemoSettings

    ui.upscale_on_gpu = make_upscale(sr, settings)
    space_settings = DemoSettings(device=str(sr.device))
    upscale = ui.build_demo(EngineState(), space_settings)
    log_failures(upscale)
    with gr.Blocks(title="Kandinsky VideoSR 6.0 Studio", fill_width=True, delete_cache=(3600, 3600)) as root:
        with gr.Tabs():
            with gr.Tab("Upscale"):
                upscale.render()
            with gr.Tab("Batch"):
                batch_tab(sr, settings)
            with gr.Tab("System"):
                gr.Markdown(system_md(report, settings))

    root.queue(default_concurrency_limit=1).launch(
        theme=ui.theme(),
        css=ui.CSS,
        allowed_paths=[str(space_settings.assets_dir), str(space_settings.examples_dir), str(settings.output_dir)],
        ssr_mode=False,
    )


if __name__ == "__main__":
    main()
