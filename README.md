<p align="center"><img src="icon.png" width="160" alt="Kandinsky VideoSR 6.0 Studio"></p>

# Kandinsky VideoSR 6.0 Studio

**A video upscaler (×2 / ×2.25 / ×4) that runs on your own PC instead of a 96 GB cloud GPU:
memory profiles for GPUs with 24 GB, 12 GB or 8 GB of VRAM, Apple Silicon and CPU-only.**

A 1-click [Pinokio](https://pinokio.co) launcher for
[Kandinsky 6.0 Video Super-Resolution](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)
by KandinskyLab: a 2-step distilled diffusion model that upscales short clips (up to 15 s,
resampled to 24 fps) and keeps their audio.

It serves the official [demo Space](https://huggingface.co/spaces/kandinskylab/Kandinsky-6.0-VSR-Demo)
UI and adds:

- **Memory profiles.** The Space needs a 96 GB ZeroGPU slot and peaks at 51 GB. Here a
  768×512 → 1536×1024 clip peaks at 19 GB in `full`, 10 GB in `low` and 6 GB in `minimum`,
  with the same output.
- **Apple Silicon, CPU and GPUs without Triton.** The model's NABLA sparse attention runs
  through compiled flex attention with Triton on NVIDIA/AMD/Intel. On Apple Silicon, the CPU
  and where Triton is missing, an exact re-implementation on plain PyTorch attention takes
  over (see *How it works*). Flex attention compiled to Metal (PyTorch 2.13+) can be turned on
  with `VSR_ATTENTION=flex`, but it froze a Mac in testing, so it is off by default.
- **Saved results.** Every upscale is written to `outputs/`.
- **Batch mode** in the web UI, for whole folders or many files.

## Requirements

| | |
|---|---|
| Disk | ~16.6 GB model (in Pinokio's shared Hugging Face cache) + ~5 GB Python environment |
| System RAM | 32 GB recommended. `low` and `minimum` keep the 13.6 GB of weights in RAM, and the result is assembled in RAM too (a 15 s ×4 clip is ~19 GB; spilled to disk when RAM is short) |
| NVIDIA | RTX 20 series and newer get CUDA 13 (driver ≥ 580) or CUDA 12.8 (driver ≥ 570). Older cards get CUDA 12.6 but are untested |
| AMD | Linux with ROCm. Windows falls back to CPU |
| Apple | Apple Silicon with 32 GB+ unified memory. Intel Macs are not supported |
| Intel | Arc and Core Ultra GPUs (XPU) |
| CPU only | Works, but takes hours per clip |

The installer picks the right PyTorch build for your GPU and driver by itself
(`server/install_torch.py`). On Windows it also installs `triton-windows`, so NVIDIA GPUs
get the fast attention path there too.

**Measured** on an RTX 5090, 5 s clip (121 frames) at 768×512. The KVAE decoder splits each
tile into vertical strips when the GPU is short of room for it (about 12% slower, same output),
so the same profile needs less memory on a smaller card:

| Profile | ×2 (→ 1536×1024) | Peak VRAM, one strip | Peak VRAM, split |
|---|---|---|---|
| `full` | 1 min 45 s (×4: 4 min 49 s) | 23.9 GB | 19.1 GB (2 strips) |
| `low` | 1 min 57 s | 14.2 GB | 9.6 GB (2 strips) |
| `minimum` | 3 min 40 s | – | 6.0 GB (4 strips) |

The first run after each start adds about a minute for compiling the attention kernels.

**Long clips on small GPUs.** The model works on a tile's whole clip at once, so its memory
grows with the clip length. Every run is capped at the GPU memory that is free when it
starts, which does not slow it down: left uncapped, PyTorch also takes optional workspace
just because it is there (the uncapped 5 s peaks above). Within the cap, a whole 15 s clip
needs 9.2 GB in `low` and 10.9 GB in `minimum`, against 7.6 and 3.2 GB for 5 s, so a 12 GB
card upscales 15 s in one pass. When the GPU has no room for that, the clip is upscaled in
overlapping time windows that fit (10 s on an 8 GB card in `minimum`), crossfaded over about
a second where they meet. Every window takes its slice of the same noise the whole clip
would get, so neighbouring windows agree: on a 15 s test clip the windowed result differed
from the whole-clip one exactly as much as two seeds differ from each other (32.5 dB), with
no jump at the joins. Windows cost some time, since the overlaps are computed twice (53 s
instead of 39 s here).

If a window still runs out of memory, it is retried shorter, and later clips of the same
size start at the window that worked. The cap is also what makes that happen on Windows,
where the NVIDIA driver would otherwise quietly spill into shared system memory, many times
slower, instead of reporting it. Memory does not grow with the size of the source either:
the clip is encoded one KVAE segment at a time and each tile waits in system RAM until its
turn, so a 1280x720 source peaks within 1 GB of a 384x256 one. `VSR_VRAM_LIMIT` caps the
app at a number of GB, to keep the rest for something else.
Time grows with the output area: ×4 has 25 tiles where ×2 has 9.

**Tested so far:** Linux + RTX 5090 (driver 620, CUDA 13.0) with every GPU profile, and the
Triton-free attention path on CUDA. Windows, macOS, AMD and Intel follow the same code paths
but haven't been run yet. Reports are welcome.

## How to use

1. In Pinokio, choose **Download from URL** and paste
   `https://github.com/ThomasEricB/kandinsky-videosr-6-studio-pinokio`.
   Then click **Install**, then **Start**. The web UI opens once the models have loaded.
2. Drop a video, pick ×2, ×2.25 or ×4, and press **Upscale**. Clips longer than 15 s are
   cut to the first 15 s, unless **No 15 s limit** is ticked (see *Videos longer than 15 s*). The **Advanced settings** set the seed, the tile overlap and an
   optional downscale of the result to HD, Full HD or 2K.

   Every run uses a new random seed, shown in the **Seed** field afterwards and in the file
   name. To repeat a result, untick **Random seed**: the field keeps the last run's seed,
   which reproduces that result exactly, or type any other seed.
3. Results are saved in `outputs/` (menu: **Open outputs**).

### Videos longer than 15 s

The model takes at most 15 s in one pass. Tick **No 15 s limit** (in **Advanced settings**
on the Upscale tab, and on the Batch tab) to upscale a whole video of any length: it is done
in overlapping windows of up to 15 s, crossfaded where they meet (see *Long clips on small
GPUs*), and written to disk as its frames are finished, sound included. So the result never
has to fit in RAM; a 40 s test clip ran with no more RAM than a 5 s one. The low-resolution
source is still read into RAM first, about 1.2 GB per minute at 768×512 (less for smaller
sources). Time grows with the length. On an RTX 5090 each 15 s window of one 768×512 output
tile took about 40 s, so ×2 of a 768×512 video (9 tiles) comes to about 6 minutes per 15 s, or
roughly 25 minutes per minute of video (an estimate from those measurements).

### Blending tiles in latent space (experimental)

The model upscales overlapping 768×512 tiles, and normally each tile is decoded back to
pixels on its own and the overlaps are blended as pixels, as in the official pipeline. Tick
**Blend tiles in latent space (faster rendering, shorter wait) (experimental)** (in
**Advanced settings** on the Upscale tab, and on the Batch tab) to blend the tiles' latents
instead and decode each frame once, in parts as large as the free GPU memory allows:

- **Faster:** an overlap is decoded once instead of once per tile. A 12 s ×4 clip (384×256 →
  1536×1024, 9 tiles) took 181 s instead of 260 s on an RTX 5090, decoding 79 s instead of
  154 s. The first run of a clip size compiles the decoder for its parts (about 40 s more).
- **Sharper overlaps:** blending the pixels of tiles that each drew their own fine detail
  averages that detail away. With pixel blending the 4-tile overlaps of that clip kept less
  than half the detail of the single-tile areas; in latent space they keep all of it.
- **What changes:** only the overlaps (38.7 dB against pixel blending there; a single-tile
  clip comes out the same). It may add a little fine grain where tiles meet. Off by default.

### Batch mode

The **Batch** tab upscales many videos in one go. Add folders or files with the buttons
(native file dialogs), or type paths one per line. Results are named
`<name>_x<scale>_s<seed>.mp4` and go to `outputs/batch/` unless you choose another folder.
With **Random seed** on, each video gets its own seed. Videos that already have a result at
that scale (with any seed, or with the fixed seed when it's off) are skipped unless
**Overwrite** is on, so an interrupted batch can be restarted. With random seeds,
**Overwrite** replaces the earlier result. **Stop** ends the batch after the current video.

### Memory profiles

`auto` (the default) picks the fastest profile that fits the free GPU memory at startup.
To choose one yourself, use **Start with memory profile** in the menu, or set `VSR_PROFILE`.

| Profile | For | What it does |
|---|---|---|
| `full` | 24 GB+ | Every model on the GPU |
| `low` | 12 GB+ | One model on the GPU at a time, the others wait in system RAM |
| `minimum` | 8 GB+ | Weights streamed from system RAM layer by layer, KVAE decoded in 4 strips |
| `cpu` | no GPU | Everything on the CPU |

On Apple Silicon, memory is shared, so `low` and `minimum` would save nothing; they run as `full`.

### All settings (Configure tab / `ENVIRONMENT`)

| Variable | Values | Default |
|---|---|---|
| `VSR_PROFILE` | `auto` `full` `low` `minimum` `cpu` | `auto` |
| `VSR_DEVICE` | `auto` `cuda` `cuda:1` `xpu` `mps` `cpu` | `auto` |
| `VSR_ATTENTION` | `auto` `flex` `sparse` | `auto` (`flex` where Triton works; `sparse` on Apple Silicon) |
| `VSR_VAE_STRIPS` | `auto` or 1–8 | `auto` (1 if the GPU has room, else 2; 4 in `minimum`) |
| `VSR_WINDOW_SECONDS` | `auto`, `0` (whole clip) or seconds per window | `auto` (whole clip if it fits) |
| `VSR_VRAM_LIMIT` | `auto` or the most GPU memory to use, in GB | `auto` (all the free memory) |
| `VSR_TILE_BATCH` | tiles per transformer pass | `1` |
| `VSR_OUTPUT_DIR` | a folder | `outputs/` |
| `VSR_GPU_YIELD` | `auto` `on` `off` | `auto` (on for Apple Silicon: hands the GPU back to macOS about 20 times a second so the Mac stays usable during a run) |

The **System** tab in the web UI shows which device, profile and attention are in use.

## API

The app is a Gradio server. When it's running, Pinokio shows its URL (normally
`http://127.0.0.1:7860`). There are two endpoints:

| Endpoint | Inputs | Returns |
|---|---|---|
| `/upscale` | `video`, `scale` (`"2"`, `"2.25"` or `"4"`), `seed`, `overlap` (0–0.5), `target` (`"none"`, `"hd"`, `"fullhd"`, `"2k"`), `random_seed`, `no_length_limit`, `latent_stitch` | `[video, stats_html, [bicubic_frame, sr_frame], seed_used]` |
| `/batch` | `files` (uploads, list), `paths` (folders/files on the app's machine, one per line), `scale`, `seed`, `overlap`, `target`, `output_folder` (`""` = default), `overwrite`, `subfolders`, `random_seed`, `no_length_limit`, `latent_stitch` | `[log_markdown, gallery]` |

`random_seed` defaults to `true`, like the checkbox: `seed` is then ignored and a new one is
drawn every call. Pass `false` to use `seed`. `no_length_limit` defaults to `false` (cut at 15 s); pass
`true` to upscale the whole video, streamed to disk. `latent_stitch` defaults to `false` (tiles
blended as pixels, like the official pipeline); pass `true` to blend them in latent space (see
*Blending tiles in latent space*).

Every `/upscale` call is also saved to `outputs/`. Calls are queued and run one at a time.

### Python

```python
# pip install gradio_client
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860")
# random seed (the default); seed_used reproduces this result later
video, stats, (bicubic, sr), seed_used = client.predict(
    handle_file("clip.mp4"), "2", 0, 0.2, "none", True, api_name="/upscale"
)
print(video, seed_used)  # local path of the downloaded mp4, and its seed

# fixed seed
video, *_ = client.predict(handle_file("clip.mp4"), "2", seed_used, 0.2, "none", False, api_name="/upscale")

# folders and/or files on the machine running the app, one per line
log, gallery = client.predict([], "/path/to/clips\n/path/to/one.mp4", "2", 42, 0.2, "none",
                              "", False, False, True, api_name="/batch")
print(log)
```

### JavaScript

```javascript
// npm install @gradio/client
import { Client, handle_file } from "@gradio/client";

const client = await Client.connect("http://127.0.0.1:7860");
const clip = await (await fetch("https://example.com/clip.mp4")).blob();
// last argument: true = random seed, false = use the seed (42 here)
const result = await client.predict("/upscale", [handle_file(clip), "2", 42, 0.2, "none", true]);
const [video, stats, frames, seedUsed] = result.data;
console.log(video.url, seedUsed);
```

### curl

```bash
URL=http://127.0.0.1:7860
# 1. upload the video
FILE=$(curl -s -F "files=@clip.mp4" $URL/gradio_api/upload | python -c 'import json,sys; print(json.load(sys.stdin)[0])')
# 2. start the job
ID=$(curl -s -X POST $URL/gradio_api/call/upscale -H 'Content-Type: application/json' \
  -d "{\"data\": [{\"path\": \"$FILE\", \"meta\": {\"_type\": \"gradio.FileData\"}}, \"2\", 42, 0.2, \"none\", false]}" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["event_id"])')
# 3. wait for the result (server-sent events). data[0].url is the upscaled mp4, data[3] the seed
#    (the last value in step 2: false = use seed 42, true = a random seed)
curl -sN $URL/gradio_api/call/upscale/$ID
```

## Troubleshooting

- **"Ran out of GPU memory"**: start with the next lower profile (the message says which).
  Long clips already fall back to shorter windows on their own; this message means even the
  shortest window (1.7 s) did not fit.
  Other GPU apps running at the same time count against the free memory: the profile is
  picked from what is free at startup, the windows from what is free when each run starts.
- **"Flex attention did not compile"** at startup: Triton (or, on a Mac, Metal) can't build
  kernels on this machine, so the slower compiler-free attention is used. On Windows, reinstall
  (it installs `triton-windows`); on a Mac, run Update to get PyTorch 2.15.
- **"Flex attention failed on a real tile"** during a run: the compiled kernels passed the
  startup check but not a full-size tile. The run carries on with the compiler-free attention
  (same result, slower); please report the message.
- **Very slow on a GPU**: check the System tab. `Attention: block-sparse SDPA` is the
  compiler-free path, which is roughly 10× slower per pass on an NVIDIA GPU than compiled flex attention.
- **Logs**: `logs/api/start.js/latest` (Pinokio's terminal shows the same).
- **Free the disk space of the model**: after **Reset**, run `hf cache delete` in Pinokio's
  terminal and select `kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers`.
  Reset alone keeps it, since other apps can share the cache.

## How it works

`install.js` clones the official Space into `app/`, creates a Python 3.12 venv, installs the
PyTorch build that `server/install_torch.py` chooses, then diffusers and KandinskyLab's public
[kandinsky-6-sr](https://github.com/kandinskylab/kandinsky-video-sr) package, then downloads
the weights. `start.js` runs `server/serve.py`, which serves the Space's UI with the ZeroGPU
parts replaced, plus the Batch and System tabs. What only makes sense on the hosted Space is
switched off or reworded: its 90 s stack-dump watchdog for stuck ZeroGPU workers, its queue
limit, and its ZeroGPU timings and 5 s wording (this app takes clips of up to 15 s). No file of the Space is modified, so **Update**
can simply `git pull` it.

The Space runs a private package on a 96 GB GPU. `server/loader.py` runs the same model
through diffusers' Kandinsky 6 SR components with its own tile loop instead:

- The clip is encoded once, then each output tile goes through the latent upscaler,
  2 denoising steps and the KVAE decoder. Tiles are blended into a canvas in system RAM
  (on disk if RAM is short), so VRAM does not grow with the output size.
- Clips too long for the GPU are split into overlapping time windows (see *Long clips on
  small GPUs*), each with its slice of the whole clip's noise, and crossfaded together.
- The KVAE decodes 4 frames at a time instead of 16 (16 needs over 25 GB for one tile, and
  the output is the same). Decoding is about two thirds of a tile's time on an NVIDIA GPU, so
  in `full` its decoder is compiled too, which makes it 25% faster with the same pixels. Where memory is short it also decodes in vertical strips, cross-faded like
  the official package does.
- With latent blending on, the denoised tiles' latents are Hann-blended into the whole
  frame's in system RAM and decoded in equal patches sized from the free GPU memory (about
  5–6 MB per latent pixel), cross-faded over 4 latents like the strips; one patch size per
  clip keeps the compiled decoder to one graph. Running out of memory halves the patches.
- `server/sparse_attention.py` computes NABLA attention without flex attention: a group of
  query blocks attends to the key blocks any of them selected, through plain
  `scaled_dot_product_attention`, with the blocks each one did not select masked out. It
  matches compiled flex attention to a cosine similarity of 0.99997, and runs on the CPU and
  any GPU.

## Credits and licenses

- Model, pipeline and demo: [KandinskyLab](https://kandinskylab.ai/),
  [kandinsky-video-sr](https://github.com/kandinskylab/kandinsky-video-sr).
  MIT.
- Diffusers integration: Hugging Face [diffusers](https://github.com/huggingface/diffusers), Apache-2.0.
- Icon: KandinskyLab's Kandinsky Super Resolution 2.0 logo (from the model repo), rearranged
  with VIDEO on a film strip.
- This launcher: MIT, see [LICENSE](LICENSE).
