# Third-Party Licenses & Notices

This project (`h3-rust`) is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)). It incorporates or adapts code, algorithms, and Metal kernel designs from the following upstream projects:

| Component | Upstream Project | License | Usage in `h3-rust` |
|---|---|---|---|
| MiniMax-H3 MLX pipeline & architecture | [`PipeNetwork/minimax-h3-mlx`](https://github.com/PipeNetwork/minimax-h3-mlx) | Apache-2.0 | Reference MLX port for DiT layout, AdaLN `ModulationCache` precompute, 3D MM-RoPE, conditioning (`h3-cond/1`), Sol-Attn, VSA, Video/Audio VAE, and upscaler conventions |
| Apple MLX & Steel Attention kernels | [`ml-explore/mlx`](https://github.com/ml-explore/mlx) (via `mlx-rs` / `mlx-sys`) | MIT | Core tensor/Metal runtime and Steel Attention kernel headers inlined into `src/sol_kernels/{tile,ops,attn_body}.metal` |
| Sol-Attn block-sparse sums kernel | `PipeNetwork/minimax-h3-mlx` (`sol_attn.py`) | Apache-2.0 | `src/sol_kernels/sum_body.metal` |
| Video Sparse Attention (VSA) SIMD-MMA | `PipeNetwork/minimax-h3-mlx` (`vsa.py`, `vsa_simd.py`) / FastVideo | Apache-2.0 | Block-sparse routing and Metal SIMD-group MMA kernel (`src/vsa_kernels/simd_v2.metal`) |
| `libwebp` *(optional dynamic link)* | [`webmproject/libwebp`](https://chromium.googlesource.com/webm/libwebp) | BSD-3-Clause | Optional `--preview-anim` animated WebP encoding via `src/webp_shim.c` (linked only when Homebrew `libwebp` is installed at build time) |
| Pillow resampling & WebP defaults | [`python-pillow/Pillow`](https://github.com/python-pillow/Pillow) | MIT-CMU | Numerical conventions for `src/pil_resize.rs` (`libImaging/Resample.c`) and `src/webp_shim.c` (`_webp.c` defaults) |

## Model Weights (Not Included)

No model weights or tokenizer artifacts are bundled in this repository. External checkpoints remain governed by their respective upstream licenses:

- **MiniMax-H3 checkpoints** (`FL2VA` / `Ref2VA` — DiT, Video VAE, Audio VAE): MiniMax-H3 model license
- **Qwen3-VL-32B text encoder**: Apache License 2.0
- **Tiny VAE preview weights (`taeh3.safetensors`)**: [`OzzyGT/taeh3`](https://huggingface.co/OzzyGT/taeh3) (optional, downloaded separately)
- **Latent Upscaler weights** (`2d` / `3d` FP16): [`LBH-123-AI/Minimax_h3_latent_Upscaler`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) (optional, placed under `<checkpoint>/Upscaler/`)
