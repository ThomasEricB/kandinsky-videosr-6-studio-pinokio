"""Pinokio entry point: the official Space UI, plus memory profiles, saved results and batch mode.

start.js runs this from the cloned Space folder (`app/`), so the Space's own `sr_demo` UI
package, `assets/` and `examples/` are used as they are, without edits. The Space itself only
runs on a 96 GB ZeroGPU slot: its `sr_demo.gpu` (the ZeroGPU worker) and `sr_demo.zero_gpu`
(CUDA-emulation patches) are replaced here, before the UI imports them, by `loader.VideoSR`,
which picks the device and memory profile.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import random
import re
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
                 delivery: str, progress=None, no_limit: bool = False, latent_stitch: bool = False) -> dict:
    """Upscale one video file to `target`. Returns what the Space's result panel shows.

    With `no_limit` the whole video is upscaled (in windows of at most 15 s) and written to
    disk as its frames are finished, so its length is limited by time, not by RAM.
    """
    from kandinsky_sr.pipeline.output_resize import resize_to_target, resolve_target_hw
    from sr_demo.media import comparison_pair

    started = time.perf_counter()
    video, fps, source_frames, truncated = loader.read_clip(source, no_limit=no_limit)
    height, width = video.shape[-2:]
    loader.log(f"▶ {source.name}: {width}×{height}, {video.shape[0]} frames at {fps} fps "
               f"({video.shape[0] / fps:.1f} s), ×{scale:g}, seed {seed}")
    reset_peak(sr.device)
    delivery = delivery if delivery and delivery != "none" else None

    def downscale(frames: torch.Tensor) -> torch.Tensor:
        target_hw = resolve_target_hw(delivery, tuple(frames.shape[-2:]))
        return resize_to_target(frames, target_hw) if target_hw is not None else frames

    middle = video.shape[0] // 2
    if no_limit:
        loader.log(f"  streaming to {target}")
        writer = loader.VideoWriter(target, fps, source, transform=downscale)
        kept: dict[str, torch.Tensor] = {}

        def sink(chunk: torch.Tensor, first: int) -> None:
            if first <= middle < first + chunk.shape[1]:
                kept["middle"] = chunk[:, middle - first:middle - first + 1].clone()
            writer.write(chunk, first)

        try:
            sr.upscale(video, scale, seed=seed, overlap=overlap, progress=progress, sink=sink,
                       latent_stitch=latent_stitch)
            writer.close()
        except BaseException:
            writer.abort()
            raise
        sr_middle = downscale(kept["middle"])
        out_h, out_w = writer.size
        frame_count = writer.written
    else:
        frames = downscale(sr.upscale(video, scale, seed=seed, overlap=overlap, progress=progress,
                                      latent_stitch=latent_stitch))
        loader.save_clip(frames, target, fps, source)
        sr_middle = frames[:, middle:middle + 1]
        out_h, out_w = frames.shape[2], frames.shape[3]
        frame_count = frames.shape[1]
    seconds = time.perf_counter() - started
    loader.log(f"✔ Saved {target} ({out_w}×{out_h}, {frame_count} frames, {seconds:.0f} s)")
    return {
        "output_path": target,
        "input_hw": (int(height), int(width)),
        "output_hw": (int(out_h), int(out_w)),
        "source_frames": source_frames,
        "frames": int(frame_count),
        "fps": fps,
        "seconds": seconds,
        "truncated": truncated,
        "peak_memory_gib": peak_memory_gib(sr.device),
        "comparison": comparison_pair(video[middle:middle + 1], sr_middle),
    }


SEED_LIMIT = 2**32
# Gradio draws a read-only number like an editable one; grey the seed out while it is random.
SEED_CSS = """
.vsr-seed input:disabled { opacity: 0.45; cursor: not-allowed; }
.vsr-seed:has(input:disabled) .label-wrap, .vsr-seed:has(input:disabled) [data-testid="block-info"] { opacity: 0.6; }
"""


def new_seed() -> int:
    return random.randrange(SEED_LIMIT)


def seed_controls(number_cls=None, **number_kwargs) -> tuple[gr.Checkbox, gr.Number]:
    """A "Random seed" checkbox (on by default) above the seed field.

    While it is on, every run draws a new seed and writes it into the field, which is then
    read-only. Unticking it keeps the last run's seed there, ready to repeat that result.
    """
    number_cls = number_cls or gr.Number
    randomize = gr.Checkbox(value=True, label="Random seed",
                            info="A new seed every run. Untick to repeat a result: the field below keeps "
                                 "the seed of the last run.")
    seed = number_cls(**{**number_kwargs, "interactive": False, "elem_classes": ["vsr-seed"]})
    randomize.change(lambda on: gr.update(interactive=not on), randomize, seed,
                     queue=False, api_visibility="private")
    return randomize, seed


# The Upscale tab's "No 15 s limit" box, handed from the event wrapper to upscale_local(),
# which the Space's own handler calls with fixed arguments.
NO_LENGTH_LIMIT = contextvars.ContextVar("no_length_limit", default=False)


# The same for the "Blend tiles in latent space" box.
LATENT_STITCH = contextvars.ContextVar("latent_stitch", default=False)


def latent_stitch_control() -> gr.Checkbox:
    return gr.Checkbox(
        value=False, label="Blend tiles in latent space (faster rendering, shorter wait) (experimental)",
        info="The video is upscaled in overlapping pieces. This joins them before they are turned back into "
             "frames, so each frame is turned back once instead of once per piece: results come sooner, most "
             "of all at ×4, and the overlaps stay as sharp as the rest. It differs from the official method "
             "only where the pieces overlap.")


def no_limit_control() -> gr.Checkbox:
    return gr.Checkbox(
        value=False, label="No 15 s limit (stream long videos to disk)",
        info="Upscale the whole video, however long, in windows of up to 15 s (the most the model "
             "takes at once), writing the result to disk as it goes. The source is held in RAM: about "
             "1.2 GB per minute at 768×512.")


@contextlib.contextmanager
def random_seed_in_space_ui(found: list):
    """While the Space builds its UI, put seed_controls() where it creates its "Seed" field.

    The Space's sr_demo/ui.py stays unmodified (Update git-pulls it), so its gr.Number call
    for the seed is intercepted instead.
    """
    original, original_dropdown = gr.Number, gr.Dropdown

    def number(*args, **kwargs):
        if kwargs.get("label") == "Seed" and not args and not found:
            found.append(seed_controls(original, **kwargs))
            return found[-1][1]
        return original(*args, **kwargs)

    def dropdown(*args, **kwargs):
        made = original_dropdown(*args, **kwargs)
        if kwargs.get("label") == "Downscale the result to" and len(found) == 1:
            found.append(no_limit_control())
            found.append(latent_stitch_control())
        return made

    gr.Number, gr.Dropdown = number, dropdown
    try:
        yield
    finally:
        gr.Number, gr.Dropdown = original, original_dropdown


def wire_local_controls(blocks: gr.Blocks, randomize: gr.Checkbox, seed: gr.Number,
                        no_limit: gr.Checkbox | None, latent_stitch: gr.Checkbox | None = None) -> bool:
    """Feed the added controls to the Space's Upscale event and show the seed it used.

    The event's inputs are (video, scale, seed, overlap, target); the Random seed, No 15 s
    limit and latent blending boxes become the sixth to eighth inputs, and the seed field an
    extra output. Returns
    False, leaving the event as it is, if a Space update changed that layout.
    """
    for block_fn in blocks.fns.values():
        if block_fn.fn is None or seed not in block_fn.inputs:
            continue
        if len(block_fn.inputs) != 5 or block_fn.inputs.index(seed) != 2:
            return False
        original = block_fn.fn

        # Parameter names are the API's:
        # /upscale(video, scale, seed, overlap, target, random_seed, no_length_limit, latent_stitch).
        def upscale(video, scale, seed, overlap, target, random_seed=True, no_length_limit=False,
                    latent_stitch=False, progress: gr.Progress = gr.Progress()):  # noqa: B008
            seed = new_seed() if random_seed else int(seed or 0)
            token = NO_LENGTH_LIMIT.set(bool(no_length_limit))
            stitch_token = LATENT_STITCH.set(bool(latent_stitch))
            try:
                return (*original(video, scale, seed, overlap, target, progress=progress), seed)
            finally:
                LATENT_STITCH.reset(stitch_token)
                NO_LENGTH_LIMIT.reset(token)

        block_fn.fn = upscale
        block_fn.inputs.append(randomize)
        if no_limit is not None:
            block_fn.inputs.append(no_limit)
            if latent_stitch is not None:
                block_fn.inputs.append(latent_stitch)
        block_fn.outputs.append(seed)
        return True
    return False


# --------------------------------------------------------------------------- Space-only behaviour


LOCAL_SPEED_HTML = """
<p style="font-size:13px;margin:4px 2px 0">Measured on an RTX 5090 for a 5 s (121-frame) 768×512 clip,
<code>full</code> profile: ×2 (1536×1024, 9 tiles) about 1 min 45 s, ×4 (3072×2048, 25 tiles) about
4 min 50 s. Time grows with the number of tiles and frames, so a 15 s clip takes about three times
as long. On GPUs without room for a whole long clip it is upscaled in overlapping time windows,
which adds about a third. <code>low</code> is about 10% slower and <code>minimum</code> about twice as slow; Apple
Silicon and the CPU are much slower. The first run after each start also compiles the attention
kernels (about a minute). The <b>System</b> tab shows which profile is in use, and the terminal
shows each tile as it finishes.</p>"""


def adapt_space_ui(ui) -> None:
    """Replace what only makes sense on the hosted Space, before its UI is built.

    - The Space dumps every thread's stack after 90 s to diagnose stuck ZeroGPU workers. Here a
      normal x2 run takes longer than that, and the dump would look like a crash.
    - Its texts give ZeroGPU timings and a 5 s limit; this app processes up to 15 s.
    - Its loguru messages ("entering GPU dispatcher") describe the ZeroGPU dispatch.
    """
    from loguru import logger

    ui.faulthandler = types.SimpleNamespace(dump_traceback_later=lambda *args, **kwargs: None,
                                            cancel_dump_traceback_later=lambda: None)
    logger.disable("sr_demo")
    space_stats_html, space_how_it_works = ui.stats_html, ui.how_it_works_html
    ui.stats_html = lambda result: space_stats_html(result).replace(
        "(the model's 5 s budget)", "(the model's 15 s limit; tick <i>No 15 s limit</i> in Advanced settings "
        "for the whole video)")
    ui.how_it_works_html = lambda assets_url: space_how_it_works(assets_url).replace(
        "only the first 121 frames (5 s) are processed",
        "only the first 361 frames (15 s) are processed, the most the model's temporal positions cover, "
        "unless <i>No 15 s limit</i> is ticked: then longer videos are upscaled in overlapping 15 s windows")
    ui.speed_html = lambda: LOCAL_SPEED_HTML
    space_header = ui.header_html
    ui.header_html = lambda *args, **kwargs: space_header(*args, **kwargs).replace(
        "for 5-second clips", "for clips of up to 15 seconds")


def adapt_space_labels(blocks: gr.Blocks) -> None:
    """Local wording for the Space's video and scale fields."""
    for block in blocks.blocks.values():
        label = getattr(block, "label", None) or ""
        if isinstance(block, gr.Video) and label.startswith("Low-resolution video"):
            block.label = "Low-resolution video (up to 15 s, or any length with No 15 s limit; resampled to 24 fps)"
        elif isinstance(block, gr.Radio) and label == "Upscale factor":
            block.info = ("×2 ≈ 2 min, ×4 ≈ 5 min for a 5 s 768×512 clip on an RTX 5090; "
                          "see Speed below")


def make_upscale(sr: loader.VideoSR, settings: loader.Settings):
    """The function the Space's "Upscale" button calls, in place of its ZeroGPU worker."""
    from sr_demo.engine import SRResult

    def upscale_local(video, scale, seed, overlap, target, progress: gr.Progress = gr.Progress()) -> SRResult:  # noqa: B008
        if not video:
            raise gr.Error("Upload a video first.", print_exception=False)
        progress(0, desc="Reading the clip")  # replaces the Space's "Starting GPU worker (ZeroGPU…)"
        scale = float(scale)
        seed = int(seed or 0)

        def report(phase: str, done: int, total: int) -> None:
            if phase == "encode":
                progress(0, desc="Encoding the clip")
            elif phase != "tiles":  # what the tile being worked on is doing
                progress((done, total), desc=f"Super-resolving tile {done + 1} of {total}: {phase}", unit="tiles")
            else:
                progress((done, total), desc=f"Super-resolving tile {done} of {total}", unit="tiles")

        source = Path(video)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = loader.unique(settings.output_dir / f"{stamp}_{result_name(source, scale, seed)}")
        try:
            return SRResult(**process_file(sr, source, path, scale, seed, float(overlap), target, report,
                                           no_limit=NO_LENGTH_LIMIT.get(),
                                           latent_stitch=LATENT_STITCH.get()))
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
    return path.suffix.lower() == ".mp4" and re.search(r"_x(2|2\.25|4)_s\d+$", path.stem) is not None


_SEED_SUFFIX = re.compile(r"_s\d+$")


def result_key(target: Path) -> Path:
    """A result path without its seed: the same video at the same scale, whatever the seed."""
    return target.with_name(_SEED_SUFFIX.sub("", target.stem))


def earlier_results(target: Path) -> list[Path]:
    """Results of the same video and scale already in the output folder, with any seed."""
    key = result_key(target).name
    if not target.parent.is_dir():
        return []
    return sorted(p for p in target.parent.glob(f"{glob_escape(key)}_s*.mp4")
                  if p != target and result_key(p).name == key)


def glob_escape(text: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", text)


def plan_batch(sources, output_root: Path, scale: float, seed: int | None,
               recursive: bool = False) -> tuple[list[tuple[Path, Path, int]], list[str]]:
    """Turn picked folders and files into (source video, result path, seed) triples.

    `seed` None gives every video its own random seed.

    A folder's videos go to `output_root/<folder name>/` (keeping the subfolder layout when
    `recursive`); single files go straight into `output_root`. When scanning a folder, the
    output folder and earlier results of this app are left out, so results are never
    upscaled again. Files picked one by one are always used.
    """
    pairs: list[tuple[Path, Path, int]] = []
    problems: list[str] = []
    taken: set[Path] = set()
    out = output_root.resolve()

    def add(source: Path, target_dir: Path, stem: str) -> None:
        video_seed = new_seed() if seed is None else seed
        target = target_dir / f"{stem}_x{scale:g}_s{video_seed}.mp4"
        n = 2
        while result_key(target) in taken:
            target = target_dir / f"{stem}-{n}_x{scale:g}_s{video_seed}.mp4"
            n += 1
        taken.add(result_key(target))
        pairs.append((source, target, video_seed))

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
                add(video, output_root / path.name / relative.parent, relative.stem)
        elif path.is_file() and path.suffix.lower() in loader.VIDEO_SUFFIXES:
            add(path, output_root, path.stem)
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
                randomize, seed = seed_controls(value=42, label="Seed", precision=0, minimum=0)
                overlap = gr.Slider(0.0, 0.5, value=0.20, step=0.05, label="Tile overlap",
                                    info="Fraction of the tile size")
                target = gr.Dropdown(TARGET_CHOICES, value="none", label="Downscale the result to")
                no_limit = no_limit_control()
                latent_stitch = latent_stitch_control()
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
           overwrite_value, subfolders_value=False, random_seed=True, no_length_limit=False,
           latent_stitch=False, progress: gr.Progress = gr.Progress()):  # noqa: B008
        scale_value = float(scale_value)
        seed_value = None if random_seed else int(seed_value or 0)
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
        seed_text = "a random seed per video" if seed_value is None else f"seed {seed_value}"
        loader.log(f"■ Batch: {len(pairs)} video(s), ×{scale_value:g}, {seed_text} → {out_root}")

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
        for number, (source, target_path, video_seed) in enumerate(pairs, start=1):
            loader.log(f"[{number}/{len(pairs)}] {source}")
            # With random seeds a result from an earlier run has another seed in its name, so
            # "already done" means any seed; with a fixed seed it means exactly this file.
            earlier = earlier_results(target_path) if seed_value is None else []
            existing = [target_path] if target_path.exists() else earlier[:1]
            if existing and not overwrite_value:
                counts["skipped"] += 1
                loader.log(f"↷ Skipped, result exists: {existing[0]}")
                lines.append(f"- `{source.name}`: skipped (exists)")
                yield "\n".join(lines), done[-24:]
                continue

            def report(phase: str, tile: int, tiles: int, number=number) -> None:
                fraction = 0 if phase == "encode" else tile / tiles
                progress((number - 1 + fraction) / len(pairs), desc=f"Video {number} of {len(pairs)}")

            try:
                result = process_file(sr, source, target_path, scale_value, video_seed, float(overlap_value),
                                      target_value, report, no_limit=bool(no_length_limit),
                                      latent_stitch=bool(latent_stitch))
                counts["written"] += 1
                for old in earlier:  # overwrite on: the new result replaces those of earlier runs
                    old.unlink(missing_ok=True)
                    loader.log(f"  Replaced {old.name}")
                (out_w, out_h) = result["output_hw"][::-1]
                lines.append(f"- `{source.name}`: {out_w}×{out_h}, {result['frames']} frames, "
                             f"seed {video_seed}, {result['seconds']:.0f} s")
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
        go, [files, paths, scale, seed, overlap, target, output, overwrite, subfolders, randomize, no_limit,
             latent_stitch],
        [log, gallery],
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
    adapt_space_ui(ui)
    found: list = []
    with random_seed_in_space_ui(found):
        upscale = ui.build_demo(EngineState(), space_settings)
    no_limit = found[1] if len(found) > 1 else None
    latent_stitch = found[2] if len(found) > 2 else None
    if not (found and wire_local_controls(upscale, *found[0], no_limit, latent_stitch)):
        loader.log("⚠ The Space's UI changed: the Random seed option is not available on the Upscale tab")
    adapt_space_labels(upscale)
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
        css=ui.CSS + SEED_CSS,
        allowed_paths=[str(space_settings.assets_dir), str(space_settings.examples_dir), str(settings.output_dir)],
        ssr_mode=False,
    )


if __name__ == "__main__":
    main()
