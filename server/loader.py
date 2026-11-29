"""Run Kandinsky VideoSR 6.0 (Kandinsky-6.0-VSR-2.0, 2-step distilled) on whatever this machine has.

The official Space runs the private `kandinsky_sr` build on a 96 GB ZeroGPU slot (51 GiB peak
for a x2 run). This module runs the same weights through the Diffusers port of the model
(`Kandinsky6SRPipeline` components), which is device-agnostic, and adds:

  * device detection (CUDA, ROCm, Intel XPU, Apple MPS, CPU);
  * memory profiles: everything on the GPU, one model at a time, or weights streamed from
    system RAM block by block;
  * NABLA sparse attention without flex attention where it can't be compiled (CPU, Windows
    without triton-windows, PyTorch older than 2.13 on a Mac), see sparse_attention.py;
  * a tile loop (adapted from the Diffusers pipeline) whose output canvas lives in system
    RAM, so the GPU only ever holds one 512x768 tile, and which reports progress.

Video reading, fps resampling, padding, delivery-size resizing and audio muxing come from the
public `kandinsky_sr` package (github.com/kandinskylab/kandinsky-video-sr), like in the Space.

Settings come from environment variables (Pinokio's ENVIRONMENT file or the Start menu):

    VSR_PROFILE     auto | full | low | minimum | cpu
    VSR_DEVICE      auto | cuda | cuda:1 | xpu | mps | cpu
    VSR_ATTENTION   auto | flex | sparse          (auto = flex where it compiles: Triton or Metal)
    VSR_DTYPE       bf16 | fp16 | fp32
    VSR_TILE_BATCH  1 | 2 | ...                   (tiles per transformer call)
    VSR_VAE_STRIPS  auto | 1 | 2 | 3 | 4          (KVAE decode strips; auto = what the profile says)
    VSR_OUTPUT_DIR  folder for saved results (default: <launcher>/outputs)
    VSR_GPU_YIELD   auto | on | off               (auto = on for Apple GPUs; see install_gpu_yield)
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import logging
import math
import os
import re
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ID = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"

# kandinsky_sr imports its own DiT, whose helpers are decorated with CUDA autocast, as a side
# effect of the video I/O modules used here. That DiT never runs (the model runs through
# Diffusers, on whatever device was picked), so the warning it prints off CUDA is only noise.
warnings.filterwarnings("ignore", message="CUDA is not available or torch_xla is imported")
NUM_STEPS = 2  # the distilled checkpoint is trained for exactly 2 evaluations per tile
GB = 1024**3
LAUNCHER_DIR = Path(__file__).resolve().parent.parent
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif"}

# Diffusers warns about native-format keys in the bundle's transformer config (they are ignored)
# and, before compilation, about eager flex attention. Neither applies here.
logging.getLogger("diffusers.configuration_utils").setLevel(logging.ERROR)

# How each profile places the three models (LU bank 7.3 GB, DiT 2.8 GB, KVAE 3.5 GB in bf16).
#   full     all on the GPU
#   low      only the model in use on the GPU (one 3.6 GB upscaler, the DiT, or the KVAE)
#   minimum  weights stay in system RAM and are streamed to the GPU layer by layer
#   cpu      no GPU
PROFILES = ("full", "low", "minimum", "cpu")
# KVAE decode strips. More strips = less decoder memory and ~12% more time; neighbouring strips
# are cross-faded over 4 latent columns (64 px), as in the official package's
# decode_spatial_splits (52 dB to the unsplit decode, no visible seam). full and low use one
# strip only when the GPU has room for it, see vae_strips_for().
PROFILE_VAE_STRIPS = {"full": 2, "low": 2, "minimum": 4, "cpu": 1}
# Pixel frames per KVAE segment. The causal convolutions carry their state across segments, so
# this only bounds memory: diffusers' default of 16 needs >25 GB to decode one 768x512 tile,
# 4 needs ~7 GB and was as fast on an RTX 5090 (10.0 s vs 9.6 s for 121 frames at 8).
VAE_SEGMENT_FRAMES = 4
VAE_STRIP_OVERLAP = 4
# Free GPU memory (GiB) auto wants before it picks a profile: the peak PyTorch reserved for a
# 121-frame tile on an RTX 5090 (x2 and x4 alike) plus a margin. Free memory is read after
# this process has created its CUDA context (~0.5 GiB), so a 12 GB card sees about 10.5-11.
#   full, 2 strips 19.1   full, 1 strip 23.9   low, 2 strips 9.6   low, 1 strip 14.2   minimum 6.0
PROFILE_MIN_FREE_GB = {"full": 20.5, "low": 10.3}
SINGLE_STRIP_MIN_FREE_GB = {"full": 25.5, "low": 15.5}


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value if value else default


@dataclass
class Settings:
    profile: str = field(default_factory=lambda: _env("VSR_PROFILE", "auto").lower())
    device: str = field(default_factory=lambda: _env("VSR_DEVICE", "auto").lower())
    attention: str = field(default_factory=lambda: _env("VSR_ATTENTION", "auto").lower())
    dtype: str = field(default_factory=lambda: _env("VSR_DTYPE", "bf16").lower())
    tile_batch: str = field(default_factory=lambda: _env("VSR_TILE_BATCH", "1"))
    vae_strips: str = field(default_factory=lambda: _env("VSR_VAE_STRIPS", "auto").lower())
    window: str = field(default_factory=lambda: _env("VSR_WINDOW_SECONDS", "auto").lower())
    gpu_yield: str = field(default_factory=lambda: _env("VSR_GPU_YIELD", "auto").lower())
    vram_limit: str = field(default_factory=lambda: _env("VSR_VRAM_LIMIT", "auto").lower())
    output_dir: Path = field(
        default_factory=lambda: Path(_env("VSR_OUTPUT_DIR", str(LAUNCHER_DIR / "outputs"))).expanduser().resolve()
    )


# --------------------------------------------------------------------------- devices


def _xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def pick_device(preference: str) -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():  # also true for ROCm builds
        return torch.device("cuda")
    if _xpu_available():
        return torch.device("xpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# VSR_VRAM_LIMIT in GiB, or None for all the free memory. Set by load().
VRAM_LIMIT_GB: float | None = None


def parse_vram_limit(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None  # auto
    return value if value > 0 else None


def memory_info(device: torch.device) -> tuple[float, float] | None:
    """(free, total) GiB on the device, or None where it can't be known.

    "Free" never exceeds VSR_VRAM_LIMIT, so everything sized from it stays under the limit.
    """
    info = _memory_info(device)
    if info is None or VRAM_LIMIT_GB is None:
        return info
    return min(info[0], VRAM_LIMIT_GB), info[1]


def _memory_info(device: torch.device) -> tuple[float, float] | None:
    try:
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            return free / GB, total / GB
        if device.type == "xpu":
            if hasattr(torch.xpu, "mem_get_info"):
                free, total = torch.xpu.mem_get_info(device)
                return free / GB, total / GB
            total = torch.xpu.get_device_properties(device).total_memory
            return total / GB, total / GB
        if device.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
            # Unified memory has no "free" figure; the cap set in load() is what a run may use.
            total = torch.mps.recommended_max_memory() / GB
            return total * MPS_MEMORY_FRACTION, total
    except Exception:  # noqa: BLE001 - memory probing is best effort
        return None
    return None


def system_ram_gb() -> tuple[float, float] | None:
    """(available, total) GiB of system RAM, standard library only."""
    try:
        if sys.platform == "linux":
            info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            kb = lambda key: int(info[key].split()[0])  # noqa: E731
            return kb("MemAvailable") / 2**20, kb("MemTotal") / 2**20
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                            ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                            ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

            status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.available / GB, status.total / GB
        if sys.platform == "darwin":
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB
            return total, total
    except Exception:  # noqa: BLE001
        return None
    return None


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        backend = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
        label = f"{name} ({backend})"
    elif device.type == "xpu":
        label = f"{torch.xpu.get_device_name(device)} (Intel XPU)"
    elif device.type == "mps":
        label = "Apple GPU (MPS)"
    else:
        label = f"CPU ({os.cpu_count()} threads)"
    memory = memory_info(device)
    if memory and device.type != "mps":
        label += f", {memory[0]:.1f} of {memory[1]:.1f} GiB free"
    ram = system_ram_gb()
    if ram:
        label += f"; system RAM {ram[0]:.0f} of {ram[1]:.0f} GiB free" if sys.platform != "darwin" \
            else f"; {ram[1]:.0f} GiB unified memory"
    return label


def auto_profile(device: torch.device) -> str:
    if device.type == "cpu":
        return "cpu"
    if device.type == "mps":
        return "full"  # unified memory: moving weights to "CPU" frees nothing
    memory = memory_info(device)
    if memory is None:
        return "low"
    for name in ("full", "low"):
        if memory[0] >= PROFILE_MIN_FREE_GB[name]:
            return name
    return "minimum"


def vae_strips_for(profile: str, device: torch.device) -> int:
    """KVAE decode strips: one where the GPU has room for the unsplit decode, else the profile's."""
    strips = PROFILE_VAE_STRIPS[profile]
    if profile in SINGLE_STRIP_MIN_FREE_GB:
        memory = memory_info(device)
        if memory is not None and memory[0] >= SINGLE_STRIP_MIN_FREE_GB[profile]:
            strips = 1
    return strips


def triton_works(device: torch.device) -> bool:
    """Whether torch.compile can generate GPU kernels here (needed for fast flex attention).

    Apple GPUs need no Triton: PyTorch 2.13 compiles flex attention to Metal shaders.
    """
    if device.type == "mps":
        return tuple(int(part) for part in re.findall(r"\d+", torch.__version__)[:2]) >= (2, 13)
    if device.type not in ("cuda", "xpu"):
        return False
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001 - a broken Triton install counts as missing
        return False
    return True


def flex_compile_problem(device: torch.device) -> str | None:
    """Compile flex attention once on a tiny block mask; returns why it failed, or None.

    Triton can import and still be unable to build kernels (no compiler, an unsupported GPU,
    a Windows install without the MSVC runtime), and that only shows up at the first tile.
    """
    try:
        import sparse_attention
        from torch.nn.attention.flex_attention import create_block_mask

        q = torch.randn(1, 2, 256, 64, device=device, dtype=torch.bfloat16)
        mask = create_block_mask(lambda b, h, qi, ki: qi >= 0, 1, 2, 256, 256, device=device,
                                 BLOCK_SIZE=sparse_attention.BLOCK)
        sparse_attention.compiled_flex_attention()(q, q, q, block_mask=mask,
                                                   kernel_options=sparse_attention.FLEX_KERNEL_OPTIONS)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        return None
    except Exception as exc:  # noqa: BLE001 - any failure means "use the fallback"
        return describe_error(exc).splitlines()[0][:200]


def _gpu_yield(*_args) -> None:
    global _GPU_YIELD_LAST
    device = _GPU_YIELD_DEVICE
    if device is None or time.perf_counter() - _GPU_YIELD_LAST < GPU_YIELD_EVERY_SECONDS:
        return
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    time.sleep(GPU_YIELD_SECONDS)
    _GPU_YIELD_LAST = time.perf_counter()


_GPU_YIELD_DEVICE: torch.device | None = None
_GPU_YIELD_LAST = 0.0


def install_gpu_yield(device: torch.device, *models: torch.nn.Module) -> int:
    """Let the rest of the machine use the GPU between blocks; returns how many hooks were added.

    On a Mac the screen is drawn by the same GPU, and PyTorch keeps it fed with work as fast
    as it can queue it, so macOS barely gets a turn and the whole machine seems to hang while
    a tile runs. After transformer, KVAE and upscaler blocks (and chunks of the block-sparse
    attention), at most every 50 ms, it waits for the GPU to finish and pauses 4 ms: about 20
    turns a second for the rest of the machine, for a few percent of speed.
    """
    global _GPU_YIELD_DEVICE
    from diffusers.models.autoencoders.autoencoder_kandinsky6_sr import Kandinsky6SRResnetBlock3D
    from diffusers.models.latent_upscaler.latent_upscaler_kandinsky6_sr import Kandinsky6SRLatentUpscalerResidualBlock
    from diffusers.models.transformers.transformer_kandinsky6_sr import Kandinsky6SRTransformerBlock

    import sparse_attention

    _GPU_YIELD_DEVICE = device
    sparse_attention.YIELD = _gpu_yield
    blocks = (Kandinsky6SRTransformerBlock, Kandinsky6SRResnetBlock3D, Kandinsky6SRLatentUpscalerResidualBlock)
    hooks = 0
    for model in models:
        for module in model.modules():
            if isinstance(module, blocks):
                module.register_forward_hook(_gpu_yield)
                hooks += 1
    return hooks


def k6sr_attention_class():
    from diffusers.models.transformers.transformer_kandinsky6_sr import Kandinsky6SRAttention

    return Kandinsky6SRAttention


def pick_dtype(preference: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(preference, torch.bfloat16)


# --------------------------------------------------------------------------- loading


@dataclass
class LoadReport:
    device: torch.device
    device_label: str
    profile: str
    attention: str
    dtype: torch.dtype
    tile_batch: int
    vae_strips: int
    load_seconds: float
    notes: list[str]
    free_gb: float | None = None  # free device memory before the models were loaded
    window_setting: str = "auto"

    def window_text(self) -> str:
        if self.window_setting not in ("", "auto"):
            return f"windows of {self.window_setting} s (VSR_WINDOW_SECONDS)"
        frames = auto_window_frames(361, self)
        if frames >= 361:
            return "a whole 15 s clip fits in one pass"
        return (f"upscaled in overlapping windows of up to {frames} frames ({frames / 24:.1f} s) "
                "to fit this GPU's memory (sized again from the free memory before every run)")

    def lines(self) -> list[str]:
        attention = {
            "flex": ("NABLA sparse, flex attention compiled to Metal" if self.device.type == "mps"
                     else "NABLA sparse, flex attention compiled with Triton"),
            "sparse": "NABLA sparse, block-gathered SDPA (no Triton needed)",
        }[self.attention]
        return [
            f"Device: {self.device_label} (before loading the models)",
            f"Profile: {self.profile} ({PROFILE_TEXT[self.profile]}), weights {str(self.dtype).removeprefix('torch.')}",
            f"Attention: {attention}; tiles per pass: {self.tile_batch}"
            f"{f', KVAE decoded in {self.vae_strips} strips' if self.vae_strips > 1 else ''}",
            f"Long clips: {self.window_text()}",
        ] + ([f"GPU memory limit: {VRAM_LIMIT_GB:g} GB (VSR_VRAM_LIMIT)"] if VRAM_LIMIT_GB is not None else []) + [
            f"Models loaded in {self.load_seconds:.1f} s",
        ] + self.notes


PROFILE_TEXT = {
    "full": "all models on the GPU",
    "low": "one model on the GPU at a time",
    "minimum": "weights streamed from system RAM",
    "cpu": "CPU only",
}


def _from_pretrained(dtype: torch.dtype):
    from diffusers import Kandinsky6SRPipeline

    try:  # install.js already put the weights in the shared HF cache; don't touch the network
        return Kandinsky6SRPipeline.from_pretrained(REPO_ID, torch_dtype=dtype, local_files_only=True)
    except OSError:
        print(f"{REPO_ID} is not in the Hugging Face cache yet: downloading (~16.6 GB).", flush=True)
        return Kandinsky6SRPipeline.from_pretrained(REPO_ID, torch_dtype=dtype)


class Residency:
    """Keeps modules on the compute device or in system RAM, as the profile says.

    `use(module)` makes sure `module` is on the device for the block. In the low profile it
    also sends every other managed module back to the CPU first, so only one model occupies
    GPU memory at a time. In the full and cpu profiles everything is already in place, and in
    the minimum profile diffusers' group offloading streams the weights itself.
    """

    def __init__(self, device: torch.device, swapping: bool) -> None:
        self.device = device
        self.swapping = swapping
        self.modules: list[torch.nn.Module] = []
        self.active: torch.nn.Module | None = None

    def manage(self, *modules: torch.nn.Module) -> None:
        self.modules.extend(modules)

    @contextmanager
    def use(self, module: torch.nn.Module):
        if self.swapping and self.active is not module:
            for other in self.modules:
                if other is not module:
                    other.to("cpu")
            _empty_cache(self.device)
            module.to(self.device)
            self.active = module
        yield


def held_gb(device: torch.device) -> float:
    """GPU memory this process's allocator holds (in use or cached), GiB."""
    if device.type == "cuda":
        return torch.cuda.memory_reserved(device) / GB
    if device.type == "xpu" and hasattr(torch.xpu, "memory_reserved"):
        return torch.xpu.memory_reserved(device) / GB
    return 0.0


def run_budget_gb(device: torch.device) -> float | None:
    """GPU memory a run may use now: what is free plus what this process already holds.

    Measured at the start of every run rather than once at startup, so a game or browser that
    took VRAM in the meantime shortens the windows instead of making the run spill or fail.
    """
    info = memory_info(device)
    if info is None:
        return None
    budget = info[0] + held_gb(device)
    return min(budget, VRAM_LIMIT_GB) if VRAM_LIMIT_GB is not None else budget


CAP_MARGIN_GB = 0.25  # for memory the allocator doesn't see (kernels, driver)
# Apple GPUs: the share of Metal's recommended working set this process may allocate. PyTorch's
# default lets MPS allocate up to 1.7x that, far past what unified memory holds next to macOS,
# so a run that needs too much swaps until the Mac freezes. Capped, it fails with an
# out-of-memory error instead, which the window and decode retries recover from.
MPS_MEMORY_FRACTION = 0.9
# How long the GPU is left to the rest of the machine after each block (see install_gpu_yield).
GPU_YIELD_SECONDS = 0.004
GPU_YIELD_EVERY_SECONDS = 0.05  # at most this often: ~20 turns a second for the screen


def can_cap(device: torch.device) -> bool:
    """Whether _memory_cap works here (CUDA and ROCm; XPU on recent PyTorch)."""
    if device.type == "cuda":
        return True
    return device.type == "xpu" and hasattr(torch.xpu, "set_per_process_memory_fraction")


def _memory_cap(device: torch.device, limit_gb: float | None) -> None:
    """Make the allocator raise out-of-memory past `limit_gb` (None: no cap).

    Without a cap, the NVIDIA driver on Windows does not fail an allocation the VRAM can't
    hold: it spills it into shared system memory, which is many times slower, so a run that
    should have been retried in shorter windows crawls instead.
    """
    if not can_cap(device):
        return
    module = torch.cuda if device.type == "cuda" else torch.xpu
    index = device.index if device.index is not None else module.current_device()
    total = module.get_device_properties(index).total_memory / GB
    fraction = 1.0 if limit_gb is None else max(0.05, min(1.0, limit_gb / total))
    try:
        module.set_per_process_memory_fraction(fraction, index)
    except Exception:  # noqa: BLE001 - the cap is a safeguard, not a requirement
        pass


def _empty_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu":
        torch.xpu.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def load(settings: Settings | None = None):
    """Load the models for this machine. Returns (VideoSR, LoadReport)."""
    global VRAM_LIMIT_GB
    settings = settings or Settings()
    started = time.perf_counter()
    notes: list[str] = []
    VRAM_LIMIT_GB = parse_vram_limit(settings.vram_limit)
    if VRAM_LIMIT_GB is None and settings.vram_limit not in ("", "auto", "0"):
        notes.append(f"VSR_VRAM_LIMIT={settings.vram_limit!r} is not a number of GB: using all the free memory.")

    device = pick_device(settings.device)
    profile = settings.profile if settings.profile != "auto" else auto_profile(device)
    if profile not in PROFILES:
        raise ValueError(f"unknown VSR_PROFILE {profile!r}; use one of auto, {', '.join(PROFILES)}")
    if device.type == "cpu":
        profile = "cpu"
    elif profile == "cpu":
        device = torch.device("cpu")
    if device.type == "mps" and profile in ("low", "minimum"):
        notes.append(f"The '{profile}' profile saves nothing on unified memory; using 'full'.")
        profile = "full"
    dtype = pick_dtype(settings.dtype)
    if device.type == "mps":
        try:
            torch.mps.set_per_process_memory_fraction(MPS_MEMORY_FRACTION)
        except Exception as error:  # noqa: BLE001 - keep running uncapped rather than not at all
            notes.append(f"Could not cap Apple GPU memory ({describe_error(error).splitlines()[0][:120]}): "
                         "a run that needs too much memory may slow the whole Mac down.")
    device_label = describe_device(device)
    memory = memory_info(device)

    attention = settings.attention
    if attention == "auto":
        # Not on Apple GPUs: there the Metal flex kernel froze a 64 GB Mac during the first
        # denoising pass of a small 4-tile clip, while the block-sparse SDPA runs (slower) without
        # trouble. VSR_ATTENTION=flex still turns it on.
        attention = "flex" if triton_works(device) and device.type != "mps" else "sparse"
    if attention == "flex" and not triton_works(device):
        notes.append("Flex attention needs Triton on a GPU, or PyTorch 2.13+ on a Mac, which is not available "
                     "here: using block-sparse SDPA.")
        attention = "sparse"
    if attention == "flex":
        problem = flex_compile_problem(device)
        if problem:
            notes.append(f"Flex attention did not compile ({problem}): using block-sparse SDPA, which is much slower.")
            attention = "sparse"

    import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as kvae

    kvae.SEGMENT_FRAMES = VAE_SEGMENT_FRAMES
    vae_strips = vae_strips_for(profile, device)
    if settings.vae_strips.isdigit():
        vae_strips = min(8, max(1, int(settings.vae_strips)))

    print(f"Loading {REPO_ID} for {device_label}, profile {profile}", flush=True)
    pipe = _from_pretrained(dtype)
    transformer, vae, bank = pipe.transformer, pipe.vae, pipe.latent_upscaler

    if device.type != "cuda":
        # The attention takes float32 queries and keys into bf16 RMSNorm weights, a mix that
        # has no fused kernel off CUDA ("Mismatch dtype between input and weight"). The same
        # weights in float32 give the same result through the fused path.
        for module in transformer.modules():
            if isinstance(module, k6sr_attention_class()):
                module.query_norm.float()
                module.key_norm.float()

    if attention == "sparse":
        import sparse_attention

        sparse_attention.install(transformer)

    residency = Residency(device, swapping=profile == "low")
    if profile == "minimum":
        cpu = torch.device("cpu")
        stream = device.type in ("cuda", "xpu")
        transformer.enable_group_offload(onload_device=device, offload_device=cpu, offload_type="block_level",
                                         num_blocks_per_group=1, use_stream=stream)
        vae.enable_group_offload(onload_device=device, offload_device=cpu, offload_type="leaf_level",
                                 use_stream=stream)
        bank.enable_group_offload(onload_device=device, offload_device=cpu, offload_type="leaf_level",
                                  use_stream=stream)
    elif profile == "low":
        residency.manage(transformer, vae, *bank._models)
    else:
        pipe.to(device)

    if attention == "flex":
        # Flex attention must run compiled: eager flex materialises the whole attention matrix.
        import sparse_attention

        if profile == "minimum" or device.type == "mps":
            # Group offloading moves weights from inside hooks that Dynamo cannot trace, so only
            # the attention call itself is compiled (about 1.5x slower per pass than whole blocks).
            # On Apple GPUs whole-block compiles are untested, while this call is checked at
            # startup and falls back to the block-sparse SDPA if it ever fails on a real tile.
            sparse_attention.install_processor(transformer, sparse_attention.CompiledFlexAttnProcessor)
        else:
            transformer.compile_repeated_blocks(fullgraph=True)
        notes.append("The first run compiles the attention kernels (about a minute); later runs reuse them.")
        if profile == "full" and device.type == "cuda":
            # Fuses the KVAE decoder's float32 norms, casts and activations around its convolutions:
            # decoding, two thirds of a tile's time on an RTX 5090, gets 25% faster, with the same
            # pixels (68.6 dB) and 1.3 GB more peak memory at 12 s, which only `full` has to spare.
            vae.decoder.compile(dynamic=False)

    gpu_yield = settings.gpu_yield == "on" or (settings.gpu_yield == "auto" and device.type == "mps")
    if gpu_yield and attention == "flex" and device.type != "mps":
        # Compiled blocks would trace the pause into their graphs (and fullgraph forbids it).
        notes.append("VSR_GPU_YIELD needs VSR_ATTENTION=sparse here (flex compiles whole blocks): off.")
        gpu_yield = False
    if gpu_yield and device.type in ("mps", "cuda"):
        install_gpu_yield(device, transformer, vae, bank)
        notes.append("GPU sharing on: the GPU is handed back to the system between blocks, so the "
                     "machine stays usable while a tile runs (a few percent slower; VSR_GPU_YIELD=off).")

    _empty_cache(device)
    tile_batch = max(1, int(settings.tile_batch)) if settings.tile_batch.isdigit() else 1
    report = LoadReport(device=device, device_label=device_label, profile=profile, attention=attention,
                        dtype=dtype, tile_batch=tile_batch, vae_strips=vae_strips, load_seconds=time.perf_counter() - started, notes=notes,
                        free_gb=memory[0] if memory else None, window_setting=settings.window)
    for line in report.lines():
        print(line, flush=True)
    return VideoSR(pipe, report, residency), report


# --------------------------------------------------------------------------- tiling


def tile_positions(length: int, tile: int, min_overlap: float, snap: int) -> list[int]:
    """Evenly spread, snap-aligned tile starts covering [0, length - tile] (as in diffusers)."""
    if tile >= length:
        return [0]
    span = (length - tile) // snap
    max_stride = max(1, math.floor(tile * (1.0 - min_overlap) / snap))
    count = math.ceil(span / max_stride) + 1
    return [round(index * span / (count - 1)) * snap for index in range(count)]


def hann_window_2d(height: int, width: int) -> torch.Tensor:
    window_y = torch.hann_window(height + 2)[1:-1]
    window_x = torch.hann_window(width + 2)[1:-1]
    return window_y[:, None] * window_x[None, :]


def edge_ramps(length: int, first: bool, last: bool, fade: int) -> torch.Tensor:
    """1 inside, a linear fade over `fade` samples at the edges that meet a neighbour."""
    ramp = torch.ones(length)
    fade = min(fade, length)
    if fade > 0:
        steps = torch.linspace(0.0, 1.0, fade + 2)[1:-1]
        if not first:
            ramp[:fade] = steps
        if not last:
            ramp[-fade:] = steps.flip(0)
    return ramp


def patch_starts(length: int, size: int) -> list[int]:
    """Evenly spread starts of `size`-long patches covering 0..length."""
    count = 1 if size >= length else math.ceil((length - size) / max(1, size - 2 * VAE_STRIP_OVERLAP)) + 1
    if count == 1:
        return [0]
    return [round(index * (length - size) / (count - 1)) for index in range(count)]


def decode_grid(height: int, width: int, max_area: int) -> tuple[int, int]:
    """(patch height, patch width) in latents for decoding a whole frame of height x width latents.

    Every patch has the same size, so a compiled decoder builds one graph per clip size, and
    neighbours share at least 2 x VAE_STRIP_OVERLAP latents to cross-fade over. Picks the
    smallest total decoded area whose patches stay within `max_area` latents.
    """
    best = None
    margin = 2 * VAE_STRIP_OVERLAP
    max_area = max(max_area, (2 * margin) ** 2)  # patches much smaller than their overlaps get nowhere
    for rows in range(1, height + 1):
        patch_h = height if rows == 1 else min(height, math.ceil((height + (rows - 1) * margin) / rows))
        for cols in range(1, width + 1):
            patch_w = width if cols == 1 else min(width, math.ceil((width + (cols - 1) * margin) / cols))
            if patch_h * patch_w > max_area:
                continue
            count = len(patch_starts(height, patch_h)) * len(patch_starts(width, patch_w))
            key = (count * patch_h * patch_w, count)
            if best is None or key < best[0]:
                best = (key, (patch_h, patch_w))
            break  # more columns only make the patches smaller and the total larger
    return best[1] if best else (min(height, 2 * margin), min(width, 2 * margin))


# Measured KVAE decode memory on an RTX 5090 (bfloat16, 4-frame segments), per latent pixel
# of the decoded area, besides the weights: about the same for 9 and 73 latent frames.
DECODE_BYTES_PER_LATENT = {"compiled": 5.6e6, "eager": 4.7e6}


@dataclass
class TilePlan:
    tiling_scale: int
    pre_upscale: float
    base_hw: tuple[int, int]  # trained tile size, at the output resolution
    tile_hw: tuple[int, int]  # the same tile at the (pre-upscaled) input resolution
    grid: list[tuple[int, int]]


class Canvas:
    """Hann-weighted sum of decoded tiles in system RAM (float16, memory-mapped when large)."""

    def __init__(self, frames: int, height: int, width: int, base_hw: tuple[int, int]) -> None:
        shape = (3, frames, height, width)
        size_gb = math.prod(shape) * 2 / GB
        ram = system_ram_gb()
        self._file = None
        if ram and size_gb > 0.4 * ram[0]:
            # Too big for comfort in RAM (long x4 clips): back it by a temporary file.
            self._file = tempfile.NamedTemporaryFile(prefix="vsr_canvas_", suffix=".bin", delete=False)
            self._file.close()
            array = np.memmap(self._file.name, dtype=np.float16, mode="w+", shape=shape)
            self.sum = torch.from_numpy(array)
            print(f"  output canvas: {size_gb:.1f} GiB, kept in a temporary file", flush=True)
        else:
            self.sum = torch.zeros(shape, dtype=torch.float16)
        self.weight = torch.zeros((height, width), dtype=torch.float32)
        self.window = hann_window_2d(*base_hw)

    def add(self, tile: torch.Tensor, top: int, left: int, window: torch.Tensor | None = None,
            unit: bool = False) -> None:
        """tile: (3, T, h, w) on any device, pixel values 0..255 (or -1..1, the KVAE's output, with `unit`).

        `window` replaces the Hann window of the trained tile size.
        """
        h, w = tile.shape[-2:]
        window = (self.window if window is None else window)[:h, :w]
        device_window = window.to(tile.device)
        for start in range(0, tile.shape[1], 16):  # frame chunks keep the float32 temporary small
            part = tile[:, start:start + 16].float()
            if unit:
                part = ((part + 1) * 128).clamp_(0, 255)
            self.sum[:, start:start + 16, top:top + h, left:left + w] += (part * device_window).half().cpu()
        self.weight[top:top + h, left:left + w] += window

    def finish(self, height: int, width: int) -> torch.Tensor:
        """(3, T, height, width) uint8, cropped to the top-left height x width."""
        frames = self.sum.shape[1]
        out = torch.empty((3, frames, height, width), dtype=torch.uint8)
        weight = self.weight[:height, :width]
        for start in range(0, frames, 16):
            part = self.sum[:, start:start + 16, :height, :width].float() / weight
            out[:, start:start + 16] = part.round_().clamp_(0, 255).to(torch.uint8)
        return out

    def close(self) -> None:
        self.sum = None
        if self._file is not None:
            gc.collect()
            try:
                os.unlink(self._file.name)
            except OSError:
                pass


# --------------------------------------------------------------------------- inference


class OutOfMemory(RuntimeError):
    pass


_ERROR_LABEL = re.compile(r"(\w*(?:Error|Exception)):")


def log(message: str) -> None:
    """Print to the terminal Pinokio shows.

    Pinokio stops a shell whose output contains "Error:" (its default break pattern), which
    would take the whole server down over one failed video. So "SomeError:" is printed as
    "SomeError -" instead.
    """
    print(_ERROR_LABEL.sub(r"\1 -", message), flush=True)


def describe_error(error: BaseException) -> str:
    message = getattr(error, "message", None)
    if type(error).__name__ == "Error" and isinstance(message, str):
        return message  # gradio.Error: already a sentence meant for the user
    text = str(error).strip().splitlines()[0] if str(error).strip() else ""
    return f"{type(error).__name__} - {text}" if text else type(error).__name__


def _is_oom(error: BaseException) -> bool:
    if isinstance(error, torch.OutOfMemoryError):
        return True
    text = str(error).lower()
    return "out of memory" in text or "mps backend out of memory" in text


def _oom_message(report: LoadReport) -> str:
    lower = {"full": "low", "low": "minimum", "minimum": "cpu"}.get(report.profile)
    hint = f" Start with the '{lower}' memory profile instead." if lower else ""
    return f"Ran out of {report.device.type.upper()} memory in the '{report.profile}' profile.{hint}"


# --------------------------------------------------------------------------- time windows
#
# The latent upscaler and the transformer work on a tile's whole clip at once, so their memory
# grows with its length: 15 s needs 2-8 GB more than 5 s (see below). Clips too long for the
# GPU are therefore upscaled in overlapping windows of frames, each one a short clip of its own,
# and crossfaded where they overlap. Every window takes its slice of the same noise the whole
# clip would get, so overlapping windows start from the same noise and agree with each other.

# Memory one tile of a 121- and a 361-frame clip needs, by (profile, KVAE strips), in GiB, on an
# RTX 5090 with expandable segments. In between it is interpolated, below 121 extrapolated.
# WINDOW_PEAK_GB is the peak PyTorch reserves when nothing stops it; WINDOW_NEED_GB the smallest
# allocator cap the clip still fits in, at the same speed and quality (binary search to 0.2 GiB).
# The difference is optional workspace, which an uncapped run takes because it is there. Runs are
# capped wherever the backend allows it (see _memory_cap), so those are sized from the need.
WINDOW_PEAK_GB = {
    ("full", 1): (23.2, 26.6), ("full", 2): (18.3, 26.6),
    ("low", 1): (13.2, 18.0), ("low", 2): (9.6, 18.0),
    ("minimum", 4): (5.6, 14.6),
}
WINDOW_NEED_GB = {
    ("full", 1): (20.0, 20.5), ("full", 2): (17.1, 19.1),
    ("low", 1): (10.3, 11.2), ("low", 2): (7.6, 9.2),
    ("minimum", 4): (3.2, 10.9),
}
WINDOW_MARGIN_GB = 0.7
MIN_WINDOW_FRAMES = 41  # 1.7 s; the model was trained on 121-frame (5 s) clips
WINDOW_OVERLAP_FRAMES = 24  # crossfaded; window starts stay on the 8-frame grid


def align_frames(frames: int) -> int:
    """Round down to the 1 + 8k frame counts the model takes."""
    return 1 + 8 * max(0, (int(frames) - 1) // 8)


def window_starts(frames: int, window: int) -> list[int]:
    """First frame of each window: steps of a multiple of 8, the last window ending at the clip's end."""
    if window >= frames:
        return [0]
    stride = max(8, 8 * ((window - 1 - WINDOW_OVERLAP_FRAMES) // 8))
    starts = list(range(0, frames - window, stride))
    return starts + [frames - window]


def auto_window_frames(frames: int, report: LoadReport, budget_gb: float | None = None) -> int:
    """The longest window that should fit in `budget_gb` (default: what was free at startup)."""
    budget_gb = report.free_gb if budget_gb is None else budget_gb
    if report.device.type == "cpu" or budget_gb is None:
        return frames
    profile = report.profile
    keys = sorted(k for k in WINDOW_PEAK_GB if k[0] == profile)
    if not keys:
        return frames
    key = (profile, report.vae_strips) if (profile, report.vae_strips) in WINDOW_PEAK_GB else keys[-1]
    p121, p361 = (WINDOW_NEED_GB if can_cap(report.device) else WINDOW_PEAK_GB)[key]
    per_frame = (p361 - p121) / 240
    budget = budget_gb - WINDOW_MARGIN_GB
    fits = 121 + (budget - p121) / per_frame
    return max(MIN_WINDOW_FRAMES, min(frames, align_frames(fits)))


def window_frames_for(frames: int, report: LoadReport, budget_gb: float | None = None) -> int:
    """Frames per window: never more than the model takes in one pass (361, 15 s)."""
    from kandinsky_sr.constants import MAX_NUM_FRAMES

    return min(MAX_NUM_FRAMES, _window_frames(frames, report, budget_gb))


def _window_frames(frames: int, report: LoadReport, budget_gb: float | None) -> int:
    setting = report.window_setting
    if setting in ("", "auto"):
        return auto_window_frames(frames, report, budget_gb)
    try:
        seconds = float(setting)
    except ValueError:
        return auto_window_frames(frames, report, budget_gb)
    if seconds <= 0:
        return frames  # 0 = always the whole clip
    return max(MIN_WINDOW_FRAMES, min(frames, align_frames(seconds * 24 + 1)))


def smaller_window(window: int) -> int | None:
    """The next window to try after running out of memory, or None at the minimum."""
    if window <= MIN_WINDOW_FRAMES:
        return None
    return max(MIN_WINDOW_FRAMES, align_frames(window * 2 // 3))


# (phase, tiles done, total): "encode", "tiles", or what the current tile is doing
# ("denoising step 1 of 2", "decoding").
ProgressHook = Callable[[str, int, int], None]


class VideoSR:
    """The loaded models plus the tile loop."""

    def __init__(self, pipe, report: LoadReport, residency: Residency) -> None:
        self.pipe = pipe
        self.report = report
        self.residency = residency
        self.device = report.device
        self.dtype = report.dtype
        self.transformer = pipe.transformer
        self.vae = pipe.vae
        self.bank = pipe.latent_upscaler
        self.scheduler = pipe.scheduler
        self.snap = int(pipe.vae_scale_factor_spatial)
        self.tile_sizes = pipe.transformer_tile_sizes
        # (scale, height, width) -> (window, budget GiB) a run had to fall back to after running
        # out of memory; later clips of that size start there instead of failing again.
        self.fitted: dict[tuple, tuple[int, float]] = {}
        self.cap_gb: float | None = None  # the allocator cap of the current run

    def plan(self, height: int, width: int, resolution_scale: float, overlap: float) -> TilePlan:
        tiling_scale, pre = (2, 1.125) if resolution_scale == 2.25 else (int(resolution_scale), 1.0)
        base_h, base_w = min(self.tile_sizes, key=lambda hw: abs(hw[1] / hw[0] - width / height))
        tile_h, tile_w = base_h // tiling_scale, base_w // tiling_scale
        tops = tile_positions(height, tile_h, overlap, self.snap)
        lefts = tile_positions(width, tile_w, overlap, self.snap)
        return TilePlan(tiling_scale, pre, (base_h, base_w), (tile_h, tile_w), [(t, l) for t in tops for l in lefts])

    def tile_hw_for(self, resolution_scale: float) -> Callable[[int, int], tuple[int, int]]:
        def tile_hw(height: int, width: int) -> tuple[int, int]:
            plan = self.plan(height, width, resolution_scale, 0.2)
            return plan.tile_hw

        return tile_hw

    def _encode(self, video: torch.Tensor) -> torch.Tensor:
        """(T, 3, H, W) uint8 in system RAM -> scaled KVAE latents (1, C, t, h, w).

        The same segments as `vae.encode`, with the same results, but each segment's pixels
        are sent to the GPU only when it is encoded: the whole window at once would need
        about 3.5 GB per 5 s of 720p source (and grows with its area), on top of the estimate
        the windows are sized from.
        """
        import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as kvae

        frames = video.shape[0]
        lengths = [min(kvae.SEGMENT_FRAMES + 1, frames)]
        while sum(lengths) < frames:
            lengths.append(min(kvae.SEGMENT_FRAMES, frames - sum(lengths)))
        cache = self.vae.encoder.make_cache()  # carries the causal convolutions across segments
        means, first = [], 0
        for length in lengths:
            pixels = video[first:first + length].permute(1, 0, 2, 3).unsqueeze(0).to(self.device, self.vae.dtype)
            pixels = pixels / 128 - 1  # the KVAE was trained on pixels / 128 - 1
            moments = self.vae.encoder(pixels, cache)
            means.append(moments[:, :moments.shape[1] // 2])  # the posterior's mean, i.e. its mode()
            del pixels, moments
            first += length
        return torch.cat(means, dim=2) * self.vae.config.scaling_factor

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        """(B, C, t, h, w) latents -> (B, 3, T, H, W) pixels 0..255 (float16 on the CPU when decoded in strips)."""
        from kandinsky_sr.core.algo.tiling_utils import blend_spatial_decode, spatial_decode_spans

        latents = latents.to(self.vae.dtype) / self.vae.config.scaling_factor
        width = latents.shape[-1]
        while True:
            spans = spatial_decode_spans(width, min(self.report.vae_strips, width), VAE_STRIP_OVERLAP)
            parts = []
            try:
                for start, end in spans:
                    video = self._decode_strip(latents[..., start:end])
                    pixels = ((video.float() + 1) * 128).clamp_(0, 255)
                    del video
                    parts.append(pixels if len(spans) == 1 else pixels.half().cpu())
                    del pixels
                return parts[0] if len(parts) == 1 else blend_spatial_decode(parts, spans, width, VAE_STRIP_OVERLAP)
            except Exception as error:
                # Decoding takes the most memory of a tile, and shorter time windows don't make
                # it smaller (it decodes 4 frames at a time): narrower strips do.
                if not _is_oom(error) or self.report.vae_strips >= min(8, width):
                    raise
            parts = []
            _empty_cache(self.device)
            self.report.vae_strips = min(8, width, self.report.vae_strips * 2)
            log(f"  ran out of memory decoding a tile; decoding in {self.report.vae_strips} strips from now on")

    def _clock(self) -> float:
        """time.perf_counter() once the device has finished the work queued so far."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "xpu":
            torch.xpu.synchronize(self.device)
        return time.perf_counter()

    def _log_tile_times(self, bar, stamps: list[float], decoded_here: bool) -> None:
        """One line for the first tile of each window: where its time went, and GPU memory."""
        steps = [later - earlier for earlier, later in zip(stamps, stamps[1:])]
        parts = [f"denoising step {n} {seconds:.1f} s" for n, seconds in enumerate(steps[:NUM_STEPS], 1)]
        if decoded_here and len(steps) > NUM_STEPS:
            parts.append(f"decoding {steps[NUM_STEPS]:.1f} s")
        memory = ""
        if self.device.type == "mps":
            memory = f"; GPU memory {torch.mps.driver_allocated_memory() / GB:.1f} GB"
        elif self.device.type == "cuda":
            memory = f"; GPU memory peak {torch.cuda.max_memory_reserved(self.device) / GB:.1f} GB"
        bar_log(bar, f"  first tile: {', '.join(parts)}{memory}")

    def _decode_room_gb(self) -> float | None:
        """Memory the decoder may still take, GiB (None: unknown)."""
        if self.device.type in ("cuda", "xpu"):
            module = torch.cuda if self.device.type == "cuda" else torch.xpu
            limit = self.cap_gb
            if limit is None:
                info = memory_info(self.device)
                if info is None:
                    return None
                return info[0] + (held_gb(self.device) - module.memory_allocated(self.device) / GB)
            return limit - module.memory_allocated(self.device) / GB
        if self.device.type == "mps":
            info = memory_info(self.device)
            return None if info is None else info[1] - torch.mps.current_allocated_memory() / GB
        ram = system_ram_gb()
        return ram[0] if ram else None

    def _stitch_latents(self, stitched: torch.Tensor, canvas: Canvas, bar, progress, done: int, total: int) -> None:
        """Decode a whole frame's blended latents (C, t, h, w, system RAM) into `canvas`.

        The frame is decoded in patches as large as the free memory allows, all of one size,
        cross-faded over VAE_STRIP_OVERLAP latents like the strips of `_decode`. Overlapping
        tiles are decoded once instead of once per tile, and their detail isn't averaged away
        (averaging the pixels of tiles that each drew their own fine detail softens it).
        Running out of memory halves the patches and decodes again.
        """
        lat_h, lat_w = stitched.shape[-2:]
        frames = (stitched.shape[1] - 1) * 4 + 1
        compiled = getattr(self.vae.decoder, "_compiled_call_impl", None) is not None
        per_latent = DECODE_BYTES_PER_LATENT["compiled" if compiled else "eager"] + 3 * frames * 256 * 2
        snap = self.snap
        with self.residency.use(self.vae), torch.no_grad():
            room = self._decode_room_gb()
            if room is None:  # as much as one tile in the profile's strips
                base_h, base_w = canvas.window.shape
                max_area = base_h * base_w // (snap * snap * self.report.vae_strips)
            else:
                max_area = int(max(0.0, room - 0.5) * 0.85 * GB / per_latent)
            while True:
                patch_h, patch_w = decode_grid(lat_h, lat_w, max_area)
                rows, cols = patch_starts(lat_h, patch_h), patch_starts(lat_w, patch_w)
                count = len(rows) * len(cols)
                try:
                    for number, (top, left) in enumerate(((r, c) for r in rows for c in cols), 1):
                        bar.set_postfix_str(f"decoding the frame, part {number}/{count}")
                        if progress:
                            progress(f"decoding the frame, part {number} of {count}", done, total)
                        piece = stitched[None, :, :, top:top + patch_h, left:left + patch_w]
                        piece = piece.to(self.device, self.vae.dtype) / self.vae.config.scaling_factor
                        video = self._decode_strip(piece)[0]
                        del piece
                        window = (edge_ramps(patch_h * snap, top == 0, top + patch_h >= lat_h,
                                             VAE_STRIP_OVERLAP * snap)[:, None]
                                  * edge_ramps(patch_w * snap, left == 0, left + patch_w >= lat_w,
                                               VAE_STRIP_OVERLAP * snap)[None, :])
                        canvas.add(video, top * snap, left * snap, window=window, unit=True)
                        del video
                    return
                except Exception as error:
                    if not _is_oom(error) or max_area <= (4 * VAE_STRIP_OVERLAP) ** 2:
                        raise
                # Outside the except block, so the failed patch's memory is released first.
                canvas.sum.zero_()
                canvas.weight.zero_()
                _empty_cache(self.device)
                max_area //= 2
                bar_log(bar, "  ran out of memory decoding the frame; retrying in smaller parts")

    def _decode_strip(self, latents: torch.Tensor) -> torch.Tensor:
        try:
            return self.vae.decode(latents, return_dict=False)[0]
        except Exception as error:
            if _is_oom(error) or getattr(self.vae.decoder, "_compiled_call_impl", None) is None:
                raise
            # The compiled decoder failed to build or run: decode eagerly from now on (same pixels).
            log(f"  compiled KVAE decoder failed ({describe_error(error).splitlines()[0][:200]}): "
                "decoding uncompiled from now on")
            self.vae.decoder._compiled_call_impl = None
            return self.vae.decode(latents, return_dict=False)[0]

    def upscale(self, video: torch.Tensor, resolution_scale: float, seed: int = 42, overlap: float = 0.2,
                progress: ProgressHook | None = None, sink: Callable | None = None,
                latent_stitch: bool = False) -> torch.Tensor | None:
        """Super-resolve a (T, 3, H, W) uint8 clip with 1 + 8k frames.

        `latent_stitch` blends the denoised tiles in latent space and decodes the whole frame
        once, instead of decoding every tile and blending pixels (see `_stitch_latents`).

        Returns (3, T, H', W') uint8, or, with a `sink`, hands it finished frames as they are
        ready, `sink(frames (3, n, H', W') uint8, index of the first)`, and returns None. A
        retry after running out of memory hands over its frames from the start again.
        """
        from kandinsky_sr.pipeline.source_padding import source_padding
        from tqdm.auto import tqdm

        if resolution_scale not in (2, 2.25, 4):
            raise ValueError(f"resolution_scale must be 2, 2.25 or 4, not {resolution_scale}")
        budget = run_budget_gb(self.device)
        window = window_frames_for(video.shape[0], self.report, budget)
        key = (float(resolution_scale), *video.shape[-2:])
        fitted = self.fitted.get(key)
        if fitted and window > fitted[0] and (budget or 0) <= fitted[1] + 1:
            window = fitted[0]  # this size ran out of memory before with as much to spare
        self.cap_gb = budget - CAP_MARGIN_GB if budget is not None and can_cap(self.device) else None
        if self.cap_gb is not None:
            _memory_cap(self.device, self.cap_gb)
        collected: dict[str, torch.Tensor] = {}
        if sink is None:
            def sink(chunk: torch.Tensor, first: int) -> None:  # noqa: F811 - collect the whole result
                if "out" not in collected:
                    collected["out"] = torch.empty((3, video.shape[0], *chunk.shape[-2:]), dtype=torch.uint8)
                collected["out"][:, first:first + chunk.shape[1]] = chunk
        retried = False
        try:
            while True:
                try:
                    self._upscale(video, float(resolution_scale), seed, overlap, progress, source_padding,
                                  tqdm, window, sink, latent_stitch)
                    if retried:
                        self.fitted[key] = (window, budget or 0)
                    return collected.get("out")
                except Exception as error:
                    if not _is_oom(error):
                        raise
                # Outside the except block: the traceback, and the GPU tensors its frames hold, is gone.
                _empty_cache(self.device)
                retry = smaller_window(min(window, video.shape[0]))
                if retry is None:
                    raise OutOfMemory(_oom_message(self.report))
                log(f"  ran out of GPU memory; retrying in windows of {retry} frames ({retry / 24:.1f} s)")
                window, retried = retry, True
        finally:
            _memory_cap(self.device, None)
            _empty_cache(self.device)

    def _upscale(self, video, resolution_scale, seed, overlap, progress, source_padding, tqdm, window, sink,
                 latent_stitch=False):
        frames, _, height, width = video.shape
        plan = self.plan(height, width, resolution_scale, overlap)
        if plan.pre_upscale != 1.0:
            # x2.25 = a 1.125x bicubic pre-upscale + the x2 model (as the official pipelines do).
            height, width = round(height * plan.pre_upscale), round(width * plan.pre_upscale)
            resized = torch.empty((frames, 3, height, width), dtype=torch.uint8)
            for start in range(0, frames, 16):
                part = F.interpolate(video[start:start + 16].float(), size=(height, width), mode="bicubic",
                                     align_corners=False, antialias=False)
                resized[start:start + 16] = part.round_().clamp_(0, 255).to(torch.uint8)
            video = resized
        # Pad bottom/right onto the VAE stride and at least one tile; cropped off at the end.
        padding = source_padding(height, width, self.snap, self.tile_hw_for(resolution_scale))
        video = padding.apply_to_video(video)
        padded_h, padded_w = video.shape[-2:]
        plan = self.plan(padded_h, padded_w, resolution_scale, overlap)
        scale = plan.tiling_scale
        base_h, base_w = plan.base_hw
        tiles = len(plan.grid)
        window = min(window, frames)
        starts = window_starts(frames, window)
        log(f"  {width}x{height} -> {width * scale}x{height * scale}, {frames} frames, "
            f"{tiles} tile{'s' if tiles != 1 else ''} of {base_w}x{base_h}"
            + (f", in {len(starts)} windows of {window} frames ({window / 24:.1f} s)" if len(starts) > 1 else ""))

        out_h, out_w = height * scale, width * scale
        # Each tile's noise for the whole clip, drawn in tile order the first time it is needed;
        # every window takes its latent frames from it.
        generator = torch.Generator("cpu").manual_seed(int(seed))  # same noise on every device
        clip_noise: list[torch.Tensor] = []
        latent_frames = (frames - 1) // 4 + 1
        total = tiles * len(starts)
        bar = tqdm(total=total, unit="tile", desc="  tiles", file=sys.stdout, dynamic_ncols=True, mininterval=1)
        try:
            # Frames from `pending_start` on may still be crossfaded with the next window; the ones
            # before the next window's start are final and go to the sink.
            pending, pending_start, previous_end = None, 0, 0
            for number, start in enumerate(starts):
                if len(starts) > 1:
                    bar_log(bar, f"  window {number + 1}/{len(starts)}: frames {start + 1}-{start + window}")
                part = self._upscale_window(
                    video[start:start + window], plan, scale, generator, clip_noise, latent_frames, start // 4,
                    bar, progress, number * tiles, total, latent_stitch)
                part = part[:, :, :out_h, :out_w]
                if pending is None:
                    pending, pending_start = part, start
                else:
                    shared = previous_end - start
                    offset = start - pending_start
                    crossfade(pending[:, offset:offset + shared], part[:, :shared])
                    pending = torch.cat([pending, part[:, shared:]], dim=1)
                previous_end = start + part.shape[1]
                final_until = starts[number + 1] if number + 1 < len(starts) else previous_end
                sink(pending[:, :final_until - pending_start], pending_start)
                pending = pending[:, final_until - pending_start:].clone()
                pending_start = final_until
                del part
        finally:
            bar.close()

    def _upscale_window(self, video, plan, scale, generator, clip_noise, latent_frames, latent_start,
                        bar, progress, done_before, total, latent_stitch=False):
        """Super-resolve one window of frames. Returns (3, T, H', W') uint8 of the padded size."""
        frames = video.shape[0]
        padded_h, padded_w = video.shape[-2:]
        base_h, base_w = plan.base_hw
        tile_h, tile_w = plan.tile_hw
        snap = self.snap
        tiles = len(plan.grid)

        # 1. Encode the window once, then upscale each latent tile with the x2 / x4 upscaler.
        if progress:
            progress("encode", done_before, total)
        bar_log(bar, "  encoding the clip…")
        with self.residency.use(self.vae), torch.no_grad():
            latents = self._encode(video)
        upscaler = self.bank._models[self.bank.config.scales.index(scale)]
        lq_tiles = []
        with self.residency.use(upscaler), torch.no_grad():
            for top, left in plan.grid:
                piece = latents[:, :, :, top // snap:(top + tile_h) // snap, left // snap:(left + tile_w) // snap]
                # Kept in system RAM until its turn: 16 tiles of a 5 s window hold ~0.6 GB.
                lq_tiles.append(upscaler(piece.to(self.dtype)).to("cpu", self.dtype))
        del latents

        # 2. Denoise each tile in two steps, decode it and blend it into the canvas (or, with
        #    latent_stitch, blend its latents into the whole frame's, decoded at the end).
        canvas = Canvas(frames, padded_h * scale, padded_w * scale, (base_h, base_w))
        stitched = stitch_weight = None
        if latent_stitch:
            lat_h, lat_w = padded_h * scale // snap, padded_w * scale // snap
            stitched = torch.zeros((self.vae.config.latent_channels, (frames - 1) // 4 + 1, lat_h, lat_w))
            stitch_weight = torch.zeros((lat_h, lat_w))
            latent_window = hann_window_2d(base_h // snap, base_w // snap)
        noise_scale = 0.7  # the LQ-latent degradation the model was trained on (sr_params.lq_noise_scale)
        batch = self.report.tile_batch
        try:
            for start in range(0, tiles, batch):
                indices = list(range(start, min(start + batch, tiles)))
                stamps = [self._clock()] if start == 0 else None
                lq = torch.cat([lq_tiles[i] for i in indices]).to(self.device).permute(0, 2, 3, 4, 1)  # (B, t, h, w, C)
                if len(clip_noise) < indices[-1] + 1:
                    # One draw for this batch over the whole clip: with a single window this is
                    # exactly the noise of an unwindowed run.
                    full = torch.randn((len(indices), latent_frames, *lq.shape[2:]), generator=generator,
                                       dtype=torch.float32)
                    clip_noise.extend(full.unbind(0))
                noise = torch.stack([clip_noise[i][latent_start:latent_start + lq.shape[1]] for i in indices])
                noise = noise.to(self.device, self.dtype)
                tile_latents = math.sqrt(1 - noise_scale**2) * lq + noise_scale * noise
                self.scheduler.set_timesteps(NUM_STEPS, device=self.device)
                with self.residency.use(self.transformer), torch.no_grad():
                    for step, t in enumerate(self.scheduler.timesteps, 1):
                        # A tile can take minutes on a Mac or the CPU: show where it is.
                        bar.set_postfix_str(f"tile {indices[-1] + 1}: denoising step {step}/{NUM_STEPS}")
                        if progress:
                            progress(f"denoising step {step} of {NUM_STEPS}", done_before + start, total)
                        anchor = torch.zeros_like(tile_latents)  # the release is anchor-free
                        anchor_mask = torch.zeros((*tile_latents.shape[:-1], 1), dtype=self.dtype, device=self.device)
                        model_input = torch.cat([tile_latents, anchor, anchor_mask], dim=-1)
                        prediction = self.transformer(hidden_states=model_input, timestep=t.expand(len(indices)),
                                                      return_dict=False)[0]
                        tile_latents = self.scheduler.step(prediction, t, tile_latents, return_dict=False)[0]
                        if stamps is not None:
                            stamps.append(self._clock())
                if latent_stitch:
                    for latent, index in zip(tile_latents.permute(0, 4, 1, 2, 3), indices):
                        top, left = (position * scale // snap for position in plan.grid[index])
                        h, w = latent.shape[-2:]
                        stitched[:, :, top:top + h, left:left + w] += latent.float().cpu() * latent_window[:h, :w]
                        stitch_weight[top:top + h, left:left + w] += latent_window[:h, :w]
                    del tile_latents, noise, lq, latent
                    if stamps is not None:
                        self._log_tile_times(bar, stamps, decoded_here=False)
                    last = indices[-1] + 1 == tiles  # its bar step waits for the decode
                    bar.update(len(indices) - last)
                    if progress and not last:
                        progress("tiles", done_before + indices[-1] + 1, total)
                    continue
                bar.set_postfix_str(f"tile {indices[-1] + 1}: decoding")
                if progress:
                    progress("decoding", done_before + start, total)
                with self.residency.use(self.vae), torch.no_grad():
                    decoded = self._decode(tile_latents.permute(0, 4, 1, 2, 3))
                for tile, index in zip(decoded, indices):
                    top, left = plan.grid[index]
                    canvas.add(tile, top * scale, left * scale)
                del decoded, tile, tile_latents, noise, lq  # `tile` would keep the decoded pixels alive
                if stamps is not None:
                    stamps.append(self._clock())
                    self._log_tile_times(bar, stamps, decoded_here=True)
                bar.update(len(indices))
                if progress:
                    progress("tiles", done_before + indices[-1] + 1, total)
            if latent_stitch:
                stitched /= stitch_weight
                self._stitch_latents(stitched, canvas, bar, progress, done_before + tiles - 1, total)
                del stitched
                bar.update(1)
                if progress:
                    progress("tiles", done_before + tiles, total)
            return canvas.finish(padded_h * scale, padded_w * scale)
        finally:
            canvas.close()


def bar_log(bar, message: str) -> None:
    """log() while a tqdm bar is on screen: printed above the bar instead of through it."""
    bar.write(_ERROR_LABEL.sub(r"\1 -", message), file=sys.stdout)
    sys.stdout.flush()


def crossfade(old: torch.Tensor, new: torch.Tensor) -> None:
    """Fade `old` (3, n, H, W) uint8 into `new` over its n frames, in place."""
    count = old.shape[1]
    for first in range(0, count, 16):  # frame chunks keep the float temporaries small
        last = min(first + 16, count)
        weight = (torch.arange(first + 1, last + 1, dtype=torch.float32) / (count + 1)).view(1, -1, 1, 1)
        mixed = old[:, first:last].float() * (1 - weight) + new[:, first:last].float() * weight
        old[:, first:last] = mixed.round_().to(torch.uint8)


# --------------------------------------------------------------------------- files


def read_clip(path: Path, max_frames: int | None = None, no_limit: bool = False) -> tuple[torch.Tensor, int, int, bool]:
    """Decode, resample to 24 fps and cut to 1 + 8k frames, as the Space does.

    The cut is to the model's 15 s unless `no_limit`; longer clips are then upscaled in windows.

    Returns (video [T, 3, H, W] uint8, fps, source frame count, truncated).
    """
    from kandinsky_sr.constants import MAX_NUM_FRAMES
    from kandinsky_sr.pipeline.video_io import clip_to_aligned_frames, read_video_tchw_uint8, resample_to_target_fps

    video, src_fps = read_video_tchw_uint8(path)
    source_frames = int(video.shape[0])
    video, fps = resample_to_target_fps(video, src_fps)
    if no_limit:
        limit = max_frames or 0  # 0: no cap, only the 1 + 8k alignment
    else:
        limit = min(MAX_NUM_FRAMES, max_frames) if max_frames else MAX_NUM_FRAMES
    truncated = 0 < limit < video.shape[0]
    video = clip_to_aligned_frames(video, limit)
    if video.shape[0] < 1:
        raise ValueError(f"{path.name} has no frames")
    return video, int(fps), source_frames, truncated


def save_clip(frames: torch.Tensor, path: Path, fps: int, source: Path | None) -> Path:
    """Write (3, T, H, W) uint8 frames as H.264 mp4, with the source's audio when it has any."""
    from kandinsky_sr.core.algo.mux import mux_video_audio

    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"  writing the mp4 ({frames.shape[3]}×{frames.shape[2]}, {frames.shape[1]} frames)…")
    try:
        return mux_video_audio(frames, None, path, fps=fps, source_video=source)
    except Exception as error:  # noqa: BLE001 - a source whose audio can't be read still gets its video
        log(f"  audio passthrough failed ({describe_error(error)}); saving the video without sound")
        return mux_video_audio(frames, None, path, fps=fps, source_video=None)


class VideoWriter:
    """An mp4 written chunk by chunk as frames are finished, so long results never sit in RAM.

    Same encoding as the package's mux_video_audio: H.264 (libx264, CRF 18, yuv420p) and the
    source's audio as AAC, mono 44.1 kHz, cut to the video's length. The audio is written
    alongside the video it belongs to. Frames handed over again (a retry after running out of
    memory starts from the first frame) are skipped. `transform` maps each chunk before
    encoding (the optional downscale).
    """

    AUDIO_RATE = 44100

    def __init__(self, path: Path, fps: int, source: Path | None = None,
                 transform: Callable[[torch.Tensor], torch.Tensor] | None = None) -> None:
        import av
        from kandinsky_sr.core.algo.mux import extract_audio_from_video

        self.av = av
        self.path = path
        self.fps = fps
        self.transform = transform
        self.written = 0
        self.size: tuple[int, int] | None = None
        self.audio = None
        if source is not None:
            try:
                self.audio = extract_audio_from_video(source, self.AUDIO_RATE)
            except Exception as error:  # noqa: BLE001 - a source whose audio can't be read still gets its video
                log(f"  audio passthrough failed ({describe_error(error)}); saving the video without sound")
        self.audio_done = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(path), mode="w")
        self.video_stream = None
        self.audio_stream = None

    def _open_streams(self, height: int, width: int) -> None:
        self.video_stream = self.container.add_stream("libx264", rate=self.fps)
        self.video_stream.width, self.video_stream.height = width, height
        self.video_stream.pix_fmt = "yuv420p"
        self.video_stream.options = {"crf": "18"}
        if self.audio is not None:
            self.audio_stream = self.container.add_stream("aac", rate=self.AUDIO_RATE)
            self.audio_stream.layout = "mono"
            self.audio_stream.bit_rate = 192_000

    def write(self, chunk: torch.Tensor, first: int) -> None:
        """chunk: (3, n, H, W) uint8 frames starting at frame `first`."""
        from fractions import Fraction

        skip = self.written - first
        if skip >= chunk.shape[1]:
            return
        if skip > 0:
            chunk = chunk[:, skip:]
        if self.transform is not None:
            chunk = self.transform(chunk)
        if self.video_stream is None:
            self._open_streams(*chunk.shape[-2:])
            self.size = (int(chunk.shape[-2]), int(chunk.shape[-1]))
        for frame_np in chunk.permute(1, 2, 3, 0).contiguous().numpy():
            frame = self.av.VideoFrame.from_ndarray(frame_np, format="rgb24")
            frame.pts = self.written
            frame.time_base = Fraction(1, self.fps)
            for packet in self.video_stream.encode(frame):
                self.container.mux(packet)
            self.written += 1
        self._write_audio(round(self.written / self.fps * self.AUDIO_RATE))

    def _write_audio(self, until: int) -> None:
        from fractions import Fraction

        if self.audio_stream is None:
            return
        until = min(until, len(self.audio))
        if until <= self.audio_done:
            return
        samples = self.audio[self.audio_done:until]
        frame = self.av.AudioFrame.from_ndarray(samples[np.newaxis, :], format="fltp", layout="mono")
        frame.sample_rate = self.AUDIO_RATE
        frame.pts = self.audio_done
        frame.time_base = Fraction(1, self.AUDIO_RATE)
        for packet in self.audio_stream.encode(frame):
            self.container.mux(packet)
        self.audio_done = until

    def close(self) -> Path:
        if self.video_stream is not None:
            for packet in self.video_stream.encode():
                self.container.mux(packet)
        if self.audio_stream is not None:
            for packet in self.audio_stream.encode():
                self.container.mux(packet)
        self.container.close()
        return self.path

    def abort(self) -> None:
        """Close and delete an unfinished file."""
        with contextlib.suppress(Exception):
            self.container.close()
        self.path.unlink(missing_ok=True)


def unique(path: Path) -> Path:
    if not path.exists():
        return path
    for n in range(2, 10_000):
        candidate = path.with_name(f"{path.stem}-{n}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(path)
