[English](README.md) | [한국어](README.ko.md)

# h3-rust

Pure-Rust MLX runtime for **MiniMax-H3** (33B joint video+audio DiT + Qwen3-VL-32B 50-layer conditioner + Video/Audio VAE) on Apple Silicon.

Compiles into 4 standalone native binaries with **4 Cargo dependencies** (`mlx-rs`, `serde`, `serde_json`, `anyhow`)—no Python, PyTorch, or `transformers` runtime required—and matches the upstream [`PipeNetwork/minimax-h3-mlx`](https://github.com/PipeNetwork/minimax-h3-mlx) implementation bit-for-bit on Metal.

## Highlights

- **18 GB Unified-Memory Operation** — combines **AdaLN `ModulationCache` precomputation** (dropping 13B `adaln_proj` params / ~25.3 GB net saving), **50-layer Qwen3-VL truncation & streaming**, and **1-block DiT shard streaming** with background OS `pread` prefetch (`--prefetch`).
- **Bit-Exact Parity** — pure-Rust Qwen2 BPE tokenizer, PNG/EXIF loader, Pillow-exact `LANCZOS`/`BICUBIC` resampler, Qwen3-VL vision tower + 50-layer language model, Video VAE encoder/decoder, Audio VAE, and DiT forward match Python MLX reference outputs.
- **Custom Metal Sparse Attention Kernels**:
  - **VSA (`--vsaf`)**: Video Sparse Attention SIMD-group MMA kernel (`src/vsa_kernels/simd_v2.metal`) with configurable `--vsa-keep` and dense warmup blocks (`--vsa-dense-blocks 0,1`).
  - **Sol-Attn (`--sol-tau1`, `--sol-tau2`)**: block-sparse routing with Metal Steel Attention (`src/sol_kernels/*.metal`), supporting `auto | conservative | balanced | aggressive` presets or per-step tau lists.
- **Compiled Runtime LoRA on Quantized Q8 Weights** — `--lora path.safetensors:strength` fuses LoRA residuals dynamically inside the compiled block graph (`--lora-compile pad` shares one compiled trace across all 50 blocks), with independent pass-2 controls (`--refine-lora`, `--refine-no-lora`).
- **Two-Stage Latent Upscaler Refine** — `--upscale 2d|3d|trilinear` (or custom `.safetensors` path) with partial re-denoise and optional pass-2 VSA/Sol-Attn (`--refine-vsa`, `--sol-tau2`).
- **Live Tiny VAE (`taeh3.safetensors`) Previews** — per-step PNG (`latest.png`) and optional half-res animated WebP (`--preview-anim`, via optional Homebrew `libwebp`).

## Binaries

| Binary | Purpose |
|---|---|
| `h3-gen` | End-to-end prompt/image (or `h3-cond/1` file) → video+audio MP4 / lossless PNG+WAV / latents |
| `h3-cond` | Standalone Rust condition encoder (`prompt` + PNG keyframes → `h3-cond/1` safetensors) |
| `h3-decode` | Standalone Video + Audio VAE decoder (`latents.safetensors` → MP4 / decoded tensors) |
| `h3-upscale` | Standalone 2D/3D/trilinear latent upscaler (`latents.safetensors` → upscaled latents) |

## Requirements

- macOS on Apple Silicon (M1/M2/M3/M4+)
- Rust toolchain (Edition 2024)
- `ffmpeg` (for MP4 encoding)
- *(Optional)* `brew install webp` — enables `--preview-anim` animated WebP previews (auto-detected via `H3_WEBP_PREFIX` or `/opt/homebrew/opt/webp`)
- MiniMax-H3 MLX-format checkpoint (default path: `~/models/MiniMax-H3/FL2VA`)

## Build

```bash
cargo build --release --bins
```

Outputs in `target/release/`: `h3-gen`, `h3-cond`, `h3-decode`, `h3-upscale`.

## Model Layout (`--checkpoint` / `-c`)

Default checkpoint directory: `~/models/MiniMax-H3/FL2VA`

```text
<checkpoint>/
├── transformer/       # MiniMax-H3 DiT shards (BF16 or Q8) + config.json
├── text_encoder/      # Qwen3-VL-32B (layers 0-49 + vision tower)
├── tokenizer/         # tokenizer.json
├── processor/         # preprocessor_config.json
├── video_vae/         # Video VAE encoder + decoder
├── audio_vae/         # DAC/BigVGAN stereo 32 kHz Audio VAE
├── Upscaler/          # Optional 2D/3D FP16 latent upscalers
└── tiny_vae/          # Optional taeh3.safetensors for live preview
```

### Tiny VAE (`taeh3.safetensors`) Live Preview
When any `--preview`, `--preview-anim`, `--preview-dir`, `--preview-every`, or `--tiny-vae` flag is passed, `h3-gen` decodes intermediate `x0` latents using **`taeh3.safetensors`** (~22 MB, [`OzzyGT/taeh3`](https://huggingface.co/OzzyGT/taeh3)).

- **Not bundled in this repo** — place it separately if you want previews.
- **Lookup order** (`--tiny-vae auto`, default):
  1. Explicit `--tiny-vae <path>`
  2. `MINIMAX_H3_TAE` environment variable
  3. `./tiny_vae/taeh3.safetensors` or `./taeh3.safetensors`
  4. `<h3-rust>/tiny_vae/taeh3.safetensors` or `<h3-rust>/taeh3.safetensors`
  5. `<checkpoint>/tiny_vae/taeh3.safetensors`, `<checkpoint>/taeh3.safetensors`, or first `*.safetensors` in `<checkpoint>/tiny_vae/`
  6. HuggingFace cache snapshot (`models--OzzyGT--taeh3`)

## Usage Examples

### 1. Single-Stage I2V (`768×1344 · 5s · 9 steps`, VSA SIMD-MMA)
If `--cond`, `--prompt`, and `--prompt-file` are omitted, `h3-gen` automatically reads `./prompt.txt` or `<h3-rust>/prompt.txt`.

```bash
H3_CACHE_MB=0 ./target/release/h3-gen \
  --checkpoint ~/models/MiniMax-H3/FL2VA \
  --image input.png \
  --prompt "Slow cinematic push-in with warm twilight reflections..." \
  --height 1344 --width 768 \
  --duration 5 --steps 9 --sampler lcm \
  --prefetch \
  --vsaf --vsa-keep 0.20 --vsa-dense-blocks 0,1 \
  --preview-anim --preview-dir ./preview \
  -o out.mp4
```

### 2. Two-Stage Latent Upscaler Refine (`2D upscaler · 1.5× · 3 refine steps`)
```bash
./target/release/h3-gen \
  --checkpoint ~/models/MiniMax-H3/FL2VA \
  --image input.png \
  --prompt-file prompt.txt \
  --refine-height 768 --refine-width 1344 \
  --duration 5 --steps 9 --sampler lcm --prefetch \
  --upscale 2d --refine-scale 1.5 --refine-steps 3 --refine-strength 0.3 \
  --refine-vsa --vsaf --vsa-keep 0.10 --vsa-dense-blocks 0,1 \
  --lora path/to/lora.safetensors:0.8 --refine-no-lora \
  --out-dir ./frames
```

### 3. Standalone Utilities (`h3-cond`, `h3-decode`, `h3-upscale`)
```bash
# Encode conditioning once and reuse across seeds
./target/release/h3-cond --prompt "..." --image first.png \
  --canvas 768x1344 --out scene.h3cond.safetensors

# Upscale saved latents
./target/release/h3-upscale pass1.safetensors --height 768 --width 1344 \
  --upscaler 2d --out upscaled.safetensors

# Decode saved latents to MP4
./target/release/h3-decode latents.safetensors --mp4 decoded.mp4
```

## Memory & Performance Tuning

| Setting | Default | Description |
|---|---:|---|
| `H3_CACHE_MB` | `0` (low-RAM) / auto | MLX buffer cache limit during DiT generation (`0` minimizes peak RAM) |
| `H3_CHUNK_TOKENS` | auto | Token-chunked FeedForward threshold for lower MLP peak memory |
| `H3_VAE_BATCH` | `6` | Batched spatial tiles decoded concurrently in Video VAE |
| `H3_VAE_CACHE_MB` | `512` | MLX buffer cache limit during Video VAE decode |
| `H3_VISION_MAX_PIXELS` | config | Override Qwen3-VL vision input pixel cap for keyframes |
| `H3_LORA_FP32` | `0` | Set `1` to evaluate LoRA residuals in FP32 instead of BF16 |
| `--prefetch` | off | Overlap OS page-cache `pread` of block `i+1` with GPU compute of block `i` |
| `--keep-cache` | off | Disable per-block `clear_cache()` (faster if you have ample RAM) |
| `--resident` | off | Keep all 50 DiT blocks resident (requires high unified memory) |

## Key CLI Flags (`h3-gen`)

| Flag | Description |
|---|---|
| `-c`, `--checkpoint` | MiniMax-H3 checkpoint directory (default: `~/models/MiniMax-H3/FL2VA`) |
| `-t`, `--transformer` | Override DiT directory (default: `<checkpoint>/transformer`) |
| `--cond` | Pre-encoded `h3-cond/1` safetensors file |
| `--prompt`, `--prompt-file` | Prompt text or file (falls back to `./prompt.txt` or `<h3-rust>/prompt.txt`) |
| `--image`, `--anchor` | Repeatable PNG keyframes and anchors (`first` / `last`) |
| `--height`, `--width`, `--duration`, `--steps` | Canvas size (multiples of 32), duration (s), and steps (defaults: `768×1344`, `5s`, `9`) |
| `--seed` | RNG seed (random if omitted) |
| `--sampler`, `--scheduler` | `euler \| lcm`, `simple \| linear_quadratic` |
| `--refine`, `--refine-scale`, `--refine-steps`, `--refine-strength` | Two-pass latent refine controls |
| `--upscale`, `--upscaler` | `2d \| 3d \| trilinear \| <path>` (reads `<checkpoint>/Upscaler/...`) |
| `--lora`, `--refine-lora`, `--refine-no-lora` | Repeatable runtime LoRA (`<path>[:strength]`) |
| `--lora-compile`, `--lora-no-compile` | `pad` (default, 1 trace) \| `shape` \| eager |
| `--vsaf`, `--vsa`, `--vsa-keep`, `--vsa-dense-blocks` | Video Sparse Attention (`--vsaf` enables Metal SIMD-MMA backend) |
| `--sol-tau1`, `--sol-tau2`, `--sol-no-compile` | Opt-in Sol-Attn block-sparse routing thresholds |
| `--preview`, `--preview-anim`, `--preview-dir`, `--tiny-vae` | Per-step PNG / animated WebP live previews |
| `-o`/`--out`, `--out-dir`, `--out-latent` | MP4 output, lossless PNG+WAV directory, or latent save |

## Measured Benchmarks (Apple M3 Pro, 18 GB Unified Memory)

*All measured timings and memory figures below were recorded on **Apple M3 Pro with 18 GB unified memory**, measuring **exclusively the `h3-gen` process** (excludes IDE/other apps): **10,957 samples @ 0.5s**.*

### Single-Stage I2V Run (`1344×768 · 124f / 5s · 9 steps`, `lcm`, VSA SIMD-MMA)
Command flags: `H3_CACHE_MB=0 h3-gen --checkpoint ~/models/MiniMax-H3/FL2VA --image input.png --height 768 --width 1344 --duration 5 --steps 9 --sampler lcm --prefetch --vsaf --vsa-keep 0.20 --vsa-dense-blocks 0,1 --seed 42 -o out.mp4`.  
Packed sequence: **`39,738` tokens** (`1,020` text + `1,008` condition), `384` sparse + `16` dense attention calls (`400` blocks streamed, `161.2 GB` prefetched via OS `pread`).

| Stage | Elapsed | MLX Active | MLX Peak | OS RSS Avg | OS RSS Peak |
|---|---:|---:|---:|---:|---:|
| Conditioning (Qwen3-VL vision `1.6s` + 50L `13.1s` + VAE enc) | `19.9s` | — | — | `0.73 GB` | `1.99 GB` |
| AdaLN `ModulationCache` (16 timesteps) | `0.1s` | — | — | — | — |
| DiT (`lcm`, 8 forwards, `648.7s/step`, `chunk=4096`) | `5189.4s` | `1.07–1.08 GB` | `8.82 GB` | `1.13 GB` | `1.31 GB` |
| Video VAE (`Bfloat16`, `H3_VAE_BATCH=6`, 196 tiles) | `374.9s` | — | `6.91 GB` | `0.12 GB` | `0.71 GB` |
| Audio VAE (32 kHz stereo) + MP4 mux | `3.3s` | — | `3.39 GB` | `0.22 GB` | `0.48 GB` |
| **Total (`1344×768 · 124f`, 5.2s clip, `5.24 MiB` MP4)** | **`5587.6s (1h 33m 08s)`** | **`1.07 GB` (DiT)** | **`8.82 GB`** | **`1.06 GB`** | **`1.99 GB`** |

> On Apple Silicon, Metal GPU buffers are accounted in MLX `active`/`peak` (not `ps` RSS). Even running a **33B DiT + Qwen3-VL-32B** over **`39,738` tokens** at native `1344×768 × 124f`, real unified memory peaks at just **`8.82 GB`**.

## License & Acknowledgments

- Source code in this repository is licensed under the [Apache License 2.0](LICENSE).
- Third-party notices and adapted kernel attributions (`PipeNetwork/minimax-h3-mlx`, Apple MLX, FastVideo/VSA, `libwebp`, Pillow) are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- **Model weights are not included** and remain governed by their respective upstream licenses.
