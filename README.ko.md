[English](README.md) | [한국어](README.ko.md)

# h3-rust

Apple Silicon에서 **MiniMax-H3** (33B 비디오+오디오 통합 DiT + Qwen3-VL-32B 50층 조건 인코더 + Video/Audio VAE)를 실행하기 위한 순수 Rust MLX 런타임입니다.

Python·PyTorch·`transformers` 없이 **4개의 Cargo 의존성**(`mlx-rs`, `serde`, `serde_json`, `anyhow`)만으로 4개의 네이티브 바이너리로 빌드되며, Metal 기준 [`PipeNetwork/minimax-h3-mlx`](https://github.com/PipeNetwork/minimax-h3-mlx)와 **비트 단위 동일(bit-exact)** 결과를 냅니다.

## 주요 장점

- **18 GB 통합 메모리 구동** — **AdaLN `ModulationCache` 사전 계산**(13B `adaln_proj` 제거, 약 25.3 GB 절감), **Qwen3-VL 50층 절단 및 1층 단위 스트리밍**, **DiT 1블록 샤드 스트리밍 + 백그라운드 OS `pread` prefetch(`--prefetch`)**를 결합했습니다.
- **Python 대비 Bit-Exact 정합성** — 순수 Rust Qwen2 BPE 토크나이저, PNG/EXIF 로더, Pillow 동일 `LANCZOS`/`BICUBIC` 리샘플러, Qwen3-VL 비전 타워 + 50층 언어 모델, Video VAE 인코더/디코더, Audio VAE, DiT forward까지 Python MLX 레퍼런스와 일치합니다.
- **커스텀 Metal 희소 어텐션 커널 내장**:
  - **VSA (`--vsaf`)**: Video Sparse Attention SIMD-group MMA 커널([`src/vsa_kernels/simd_v2.metal`](src/vsa_kernels/simd_v2.metal)), `--vsa-keep` 및 `--vsa-dense-blocks 0,1` 제어 지원.
  - **Sol-Attn (`--sol-tau1`, `--sol-tau2`)**: Metal Steel Attention 기반 블록 희소 라우팅([`src/sol_kernels/`](src/sol_kernels)), `auto | conservative | balanced | aggressive` 프리셋 및 스텝별 리스트 지원.
- **양자화 Q8 가중치 + 컴파일 런타임 LoRA** — `--lora 경로:강도`로 컴파일된 블록 그래프 안에서 런타임 잔차 적용(`--lora-compile pad` 기본값으로 50블록이 단일 트레이스 공유), Pass 2 별도 제어(`--refine-lora`, `--refine-no-lora`) 지원.
- **2단계 잠재 업스케일러 리파인** — `--upscale 2d|3d|trilinear`(또는 직접 경로) + 부분 재디노이징 및 Pass 2 VSA/Sol-Attn(`--refine-vsa`, `--sol-tau2`) 지원.
- **Tiny VAE (`taeh3.safetensors`) 실시간 프리뷰** — 스텝별 PNG(`latest.png`) 및 절반 해상도 애니메이션 WebP(`--preview-anim`, 선택적 Homebrew `libwebp`) 출력.

## 포함 바이너리

| 바이너리 | 용도 |
|---|---|
| `h3-gen` | 프롬프트/이미지(또는 `h3-cond/1` 파일) → 비디오+오디오 MP4 / 무손실 PNG+WAV / latent 생성 |
| `h3-cond` | 독립 실행 조건 인코더 (`prompt` + PNG 키프레임 → `h3-cond/1` safetensors) |
| `h3-decode` | 독립 실행 Video + Audio VAE 디코더 (`latents.safetensors` → MP4 / 디코딩 텐서) |
| `h3-upscale` | 독립 실행 2D/3D/trilinear 잠재 업스케일러 (`latents.safetensors` → 업스케일 latent) |

## 요구 사항

- Apple Silicon macOS (M1/M2/M3/M4+)
- Rust 툴체인 (Edition 2024)
- `ffmpeg` (MP4 인코딩용)
- *(선택)* `brew install webp` — `--preview-anim` 애니메이션 WebP 프리뷰 활성화 (`H3_WEBP_PREFIX` 또는 `/opt/homebrew/opt/webp` 자동 탐색)
- MiniMax-H3 MLX 형식 체크포인트 (기본 경로: `~/models/MiniMax-H3/FL2VA`)

## 빌드

```bash
cargo build --release --bins
```

빌드 결과물(`target/release/`): `h3-gen`, `h3-cond`, `h3-decode`, `h3-upscale`.

## 모델 디렉터리 구성 (`--checkpoint` / `-c`)

기본 체크포인트 경로: `~/models/MiniMax-H3/FL2VA`

```text
<checkpoint>/
├── transformer/       # MiniMax-H3 DiT 샤드 (BF16 또는 Q8) + config.json
├── text_encoder/      # Qwen3-VL-32B (0~49층 + 비전 타워)
├── tokenizer/         # tokenizer.json
├── processor/         # preprocessor_config.json
├── video_vae/         # Video VAE 인코더 + 디코더
├── audio_vae/         # DAC/BigVGAN 스테레오 32 kHz Audio VAE
├── Upscaler/          # (선택) 2D/3D FP16 잠재 업스케일러
└── tiny_vae/          # (선택) 실시간 프리뷰용 taeh3.safetensors
```

### Tiny VAE (`taeh3.safetensors`) 실시간 프리뷰
`--preview`, `--preview-anim`, `--preview-dir`, `--preview-every`, `--tiny-vae` 중 하나를 지정하면 [`OzzyGT/taeh3`](https://huggingface.co/OzzyGT/taeh3)의 **`taeh3.safetensors`**(~22 MB)로 디노이징 중간 `x0` latent를 프리뷰로 디코딩합니다.

- **저장소에 기본 포함되어 있지 않으며**, 필요 시 별도로 배치하세요.
- **탐색 순서** (`--tiny-vae auto` 기본값):
  1. 명시한 `--tiny-vae <경로>`
  2. `MINIMAX_H3_TAE` 환경변수
  3. `./tiny_vae/taeh3.safetensors` 또는 `./taeh3.safetensors`
  4. `<h3-rust>/tiny_vae/taeh3.safetensors` 또는 `<h3-rust>/taeh3.safetensors`
  5. `<checkpoint>/tiny_vae/taeh3.safetensors`, `<checkpoint>/taeh3.safetensors` 또는 `<checkpoint>/tiny_vae/` 내 첫 번째 `*.safetensors`
  6. HuggingFace 캐시 스냅샷 (`models--OzzyGT--taeh3`)

## 사용 예시

### 1. 1단계 I2V (`768×1344 · 5초 · 9스텝`, VSA SIMD-MMA)
`--cond`, `--prompt`, `--prompt-file`을 모두 생략하면 `./prompt.txt` → `<h3-rust>/prompt.txt`를 자동으로 읽습니다.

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

### 2. 2단계 잠재 업스케일러 리파인 (`2D 업스케일러 · 1.5× · 리파인 3스텝`)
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

### 3. 개별 유틸리티 (`h3-cond`, `h3-decode`, `h3-upscale`)
```bash
# 조건 임베딩 1회 인코딩 후 여러 시드에 재사용
./target/release/h3-cond --prompt "..." --image first.png \
  --canvas 768x1344 --out scene.h3cond.safetensors

# 저장된 latent 업스케일
./target/release/h3-upscale pass1.safetensors --height 768 --width 1344 \
  --upscaler 2d --out upscaled.safetensors

# 저장된 latent를 MP4로 디코딩
./target/release/h3-decode latents.safetensors --mp4 decoded.mp4
```

## 메모리 및 성능 튜닝

| 설정 | 기본값 | 설명 |
|---|---:|---|
| `H3_CACHE_MB` | `0` (저메모리) / 자동 | DiT 실행 중 MLX 버퍼 캐시 상한 (`0`으로 설정 시 피크 RAM 최소화) |
| `H3_CHUNK_TOKENS` | 자동 | FeedForward 토큰 청킹 기준 (MLP 피크 메모리 절감) |
| `H3_VAE_BATCH` | `6` | Video VAE 동시 디코딩 공간 타일 배치 크기 |
| `H3_VAE_CACHE_MB` | `512` | Video VAE 디코딩 중 MLX 버퍼 캐시 상한 |
| `H3_VISION_MAX_PIXELS` | 설정값 | 키프레임 Qwen3-VL 비전 입력 최대 픽셀 수 오버라이드 |
| `H3_LORA_FP32` | `0` | `1` 설정 시 LoRA 잔차를 BF16 대신 FP32로 계산 |
| `--prefetch` | 꺼짐 | 블록 `i` 연산 중 블록 `i+1` OS 페이지 캐시 `pread` 병렬 선읽기 |
| `--keep-cache` | 꺼짐 | 블록별 `clear_cache()` 비활성화 (여유 RAM 환경에서 속도 우선) |
| `--resident` | 꺼짐 | 50블록 전체 상주 (대용량 통합 메모리 전용) |

## 주요 CLI 옵션 (`h3-gen`)

| 옵션 | 설명 |
|---|---|
| `-c`, `--checkpoint` | MiniMax-H3 체크포인트 폴더 (기본값: `~/models/MiniMax-H3/FL2VA`) |
| `-t`, `--transformer` | DiT 폴더 오버라이드 (기본값: `<checkpoint>/transformer`) |
| `--cond` | 사전 인코딩된 `h3-cond/1` safetensors 파일 |
| `--prompt`, `--prompt-file` | 프롬프트 문자열/파일 (생략 시 `./prompt.txt` → `<h3-rust>/prompt.txt` 자동 로드) |
| `--image`, `--anchor` | PNG 키프레임 및 앵커(`first` / `last`), 반복 지정 가능 |
| `--height`, `--width`, `--duration`, `--steps` | 해상도(32 배수), 길이(초), 스텝 수 (기본값: `768×1344`, `5s`, `9`) |
| `--seed` | 난수 시드 (생략 시 랜덤) |
| `--sampler`, `--scheduler` | `euler \| lcm`, `simple \| linear_quadratic` |
| `--refine`, `--refine-scale`, `--refine-steps`, `--refine-strength` | 2단계 리파인 설정 |
| `--upscale`, `--upscaler` | `2d \| 3d \| trilinear \| <경로>` (`<checkpoint>/Upscaler/...` 기준) |
| `--lora`, `--refine-lora`, `--refine-no-lora` | 런타임 LoRA (`<경로>[:강도]`, 반복 지정 가능) |
| `--lora-compile`, `--lora-no-compile` | `pad` (기본값, 단일 트레이스) \| `shape` \| eager |
| `--vsaf`, `--vsa`, `--vsa-keep`, `--vsa-dense-blocks` | Video Sparse Attention (`--vsaf`로 Metal SIMD-MMA 커널 활성화) |
| `--sol-tau1`, `--sol-tau2`, `--sol-no-compile` | Sol-Attn 블록 희소 라우팅 임계값 (옵트인) |
| `--preview`, `--preview-anim`, `--preview-dir`, `--tiny-vae` | 스텝별 PNG / 애니메이션 WebP 실시간 프리뷰 |
| `-o`/`--out`, `--out-dir`, `--out-latent` | MP4 출력, 무손실 PNG+WAV 폴더, latent 저장 |

## 실측 벤치마크 (Apple M3 Pro, 18 GB 통합 메모리)

*아래의 모든 실측 소요 시간 및 메모리 수치는 **Apple M3 Pro (18 GB 통합 메모리)** 환경에서 **`h3-gen` 프로세스 단독**으로 측정했습니다(타 앱·IDE 제외, `0.5s` 간격 **`10,957` 샘플**).*

### 1단계 I2V 실측 (`1344×768 · 124프레임 / 5초 · 9스텝`, `lcm`, VSA SIMD-MMA)
실행 옵션: `H3_CACHE_MB=0 h3-gen --checkpoint ~/models/MiniMax-H3/FL2VA --image input.png --height 768 --width 1344 --duration 5 --steps 9 --sampler lcm --prefetch --vsaf --vsa-keep 0.20 --vsa-dense-blocks 0,1 --seed 42 -o out.mp4`.  
패킹 시퀀스: **`39,738` 토큰** (`1,020` 텍스트 + `1,008` 조건), 희소 어텐션 `384`회 + 밀집 `16`회 (스트리밍 블록 `400`개, OS `pread` 선읽기 `161.2 GB`).

| 단계 | 소요 시간 | MLX Active | MLX Peak | OS RSS 평균 | OS RSS 피크 |
|---|---:|---:|---:|---:|---:|
| 조건 인코딩 (Qwen3-VL 비전 `1.6s` + 50층 `13.1s` + VAE 인코더) | `19.9s` | — | — | `0.73 GB` | `1.99 GB` |
| AdaLN `ModulationCache` (16 timesteps) | `0.1s` | — | — | — | — |
| DiT (`lcm`, 8회 forward, `648.7s/step`, `chunk=4096`) | `5189.4s` | `1.07–1.08 GB` | `8.82 GB` | `1.13 GB` | `1.31 GB` |
| Video VAE (`Bfloat16`, `H3_VAE_BATCH=6`, 196타일) | `374.9s` | — | `6.91 GB` | `0.12 GB` | `0.71 GB` |
| Audio VAE (32 kHz 스테레오) + MP4 먹싱 | `3.3s` | — | `3.39 GB` | `0.22 GB` | `0.48 GB` |
| **전체 합계 (`1344×768 · 124f`, 5.2초 영상, `5.24 MiB` MP4)** | **`5587.6s (1시간 33분 08초)`** | **`1.07 GB` (DiT)** | **`8.82 GB`** | **`1.06 GB`** | **`1.99 GB`** |

> Apple Silicon에서 Metal GPU 버퍼는 `ps` RSS가 아니라 MLX `active`/`peak`에 집계됩니다. **33B DiT + Qwen3-VL-32B**를 원본 `1344×768 · 124f`(`39,738` 토큰)로 실행해도 실제 통합 메모리 피크는 **`8.82 GB`**에 불과합니다.

## 라이선스 및 출처 고지

- 본 저장소의 소스코드는 [Apache License 2.0](LICENSE)으로 배포됩니다.
- 포함된 커널 및 참조 프로젝트(`PipeNetwork/minimax-h3-mlx`, Apple MLX, FastVideo/VSA, `libwebp`, Pillow)의 저작권·라이선스 고지는 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)에 정리되어 있습니다.
- **모델 가중치는 포함되어 있지 않으며**, 각 업스트림 모델의 라이선스를 따릅니다.
