# ImageGen Workbench

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rajneet-kr/imagegen-workbench/blob/main/colab_launcher.ipynb)

A local-first **Generative AI Synthesis & Defect Analysis Workbench** built with PyTorch, Hugging Face `diffusers`, and Gradio 6, engineered and benchmarked on an **8 GB NVIDIA GeForce RTX 4060 Laptop GPU** under Windows 11 WDDM.

---

## 1. Workbench Overview (6 Tabs)

1. **Tab 1 — Synthesis Studio:** Single-model generation across `sd15`, `sdxl_turbo`, `biggan_deep_256`, and `vae_sd15` with prompt presets, dynamic model-aware controls, live CUDA/NVML telemetry, embedded PNG `tEXt` (`imagegen.request`) metadata, and one-click **Send to Audit** / **Send to Arena**.
2. **Tab 2 — Architecture Arena:** Matched-stimulus comparison across all 4 architectures including the **3-panel honest VAE column** (reconstruction, prior sample $z \sim \mathcal{N}(0, I)$, and noisy latent decode), paired with sharpness, color entropy, and CLIP alignment metrics.
3. **Tab 3 — Latent Space Explorer:**
   - **3a. Autoencoder:** 48:1 KL-VAE compression inspection, 4-channel maps, latent histogram vs $\mathcal{N}(0, I)$, difference heatmap, Gaussian noise $\sigma$ degradation curve (PSNR/SSIM), and SLERP strips.
   - **3b. GAN (BigGAN):** Truncation ($\psi$) sweep, CLIP diversity-vs-fidelity curve, seed-to-seed SLERP, and class-embedding interpolation.
   - **3c. Diffusion (SD 1.5):** Initial noise ($x_T$) SLERP with deterministic DDIM ($\eta=0$) vs stochastic Euler-a comparison, neighbor smoothness score, and CFG sweep strip.
4. **Tab 4 — NVIDIA Optimization Lab:** Interactive ablation runner comparing optimization profiles (`P0`, `P1b`, `P1`, `P2`, `P3`) with warm-up exclusion, IQR error bars, SM clock/thermal throttle detection, SSIM parity checks, and CSV/PNG/Markdown export.
5. **Tab 5 — Defect & Limitation Audit:** Automated diagnostic proxy inspection (Laplacian variance, RGB color entropy, Canny edge density, Hough line dominance, HSV saturation clipping, CLIP attribute scores, optional `rapidocr-onnxruntime` OCR match) + advisory defect suggestions with required manual confirmation into SQLite, per-category `gr.BarPlot`, and template-grounded limitations drafts.
6. **Tab 6 — History, Diff & Export:** Filterable SQLite run browser, JSON telemetry/audit inspector, `gr.ImageSlider` side-by-side Run A vs Run B diff viewer, deterministic **Reproduce** verification (pixel SHA-256 + SSIM), and one-click `.zip` Report Bundle export.

---

## 2. Measured RTX 4060 Optimization Results (`docs/results/cs3_main/`)

Executed offline on **NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB total, 7,000 MiB usable WDDM ceiling)** with PyTorch `2.14.1+cu130` (`CUDA 13.0`), `diffusers 0.43.0`, and `nvidia-ml-py`:

| Model | Profile | Key Flags | Median Latency (ms) | IQR (ms) | Peak Torch Alloc (MiB) | Speedup vs P0 | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `sd15` (512px, 25 steps) | `P0` | FP32, TF32 off, vanilla attn | 8,094.70 | 12.41 | 6,261.65 | 1.000x | `ok` (exceeds 7,000 MiB NVML ceiling) |
| `sd15` (512px, 25 steps) | `P1b` | FP32, TF32 on, vanilla attn | 6,534.49 | 450.03 | 6,261.65 | 1.239x | `ok` |
| `sd15` (512px, 25 steps) | `P1` | FP16, TF32 on, vanilla attn | 3,582.47 | 6.32 | 3,145.11 | 2.260x | `ok` (-3,116.54 MiB) |
| `sd15` (512px, 25 steps) | **`P2`** | **FP16 + TF32 + SDPA + VAE slicing** | **2,600.96** | **0.73** | **2,675.17** | **3.112x** | **`ok` (-3,586.48 MiB, -57.3%)** |
| `biggan_deep_256` (256px) | `P0` | FP32 | 42.71 | 1.41 | 590.58 | 1.000x | `ok` |
| `biggan_deep_256` (256px) | `P1` | FP16 + TF32 | 39.19 | 0.89 | 294.27 | 1.090x | `ok` (-296.31 MiB) |
| `sdxl_turbo` (512px, 2 steps) | `P2` | FP16 + SDPA (no offload) | — | — | — | — | `unsupported` (exceeds 8 GB ceiling) |
| `sdxl_turbo` (512px, 2 steps) | **`P3`** | **FP16 + SDPA + CPU offload + fp16-fix VAE** | **5,990.81** | **425.79** | **5,083.22** | — | **`ok` (5,270.0 MiB NVML delta)** |

Visual charts and raw tables are saved in [`docs/results/cs3_main/`](docs/results/cs3_main/summary.md):
- Latency, peak VRAM, and speedup charts: [`latency_by_profile.png`](docs/results/cs3_main/latency_by_profile.png), [`vram_by_profile.png`](docs/results/cs3_main/vram_by_profile.png), [`speedup_vs_p0.png`](docs/results/cs3_main/speedup_vs_p0.png)
- Model x Category heatmaps & contact sheets: [`heatmap_clip.png`](docs/results/cs3_main/heatmap_clip.png), [`heatmap_sharpness.png`](docs/results/cs3_main/heatmap_sharpness.png), [`contact_sheets/`](docs/results/cs3_main/contact_sheets/)

### Engineering Highlights for Windows 8 GB VRAM
- **Single-model `ModelManager` state machine (`RLock`)**: Only one heavy model resides on CUDA at a time; explicit 9-step swap eviction + leak verification (`150 MiB` tolerance) prevents fragmentation across runs.
- **Exception-safe OOM recovery ladder**: On `torch.cuda.OutOfMemoryError`, the handler stores the message and exits the `except` block **before** calling `gc.collect()` + `torch.cuda.empty_cache()` so exception frames never pin dead CUDA tensors.
- **WDDM device-level NVML telemetry**: 50 ms background `pynvml` sampler reads device-level `used`/`free`/`total` VRAM, SM clocks, temperature, and power instead of broken per-process WDDM queries.

---

## 3. Reproducible Setup Instructions

### Run Free on Google Colab (T4 GPU)
Click the **Open in Colab** badge at the top of this README (or open [`colab_launcher.ipynb`](colab_launcher.ipynb)), select **Runtime -> Change runtime type -> T4 GPU**, and run the 3 code cells to launch the workbench with a public `*.gradio.live` URL.

### Prerequisites (Local Windows)
- Windows 10/11 with an NVIDIA GPU (Driver >= 560+ / CUDA 13.0+ wheel support; tested on Driver `610.91`)
- Python `3.12`
- Do **not** install system CUDA toolkit, Triton, or `xformers` (PyTorch built-in SDPA `AttnProcessor2_0` is used natively on Windows).

### Fresh-Clone Installation

```powershell
# 1. Create and activate Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch + torchvision CUDA 13.0 wheels FIRST
pip install --index-url https://download.pytorch.org/whl/cu130 torch torchvision

# 3. Install workbench dependencies and editable package
pip install -r requirements.txt
pip install -e . --no-deps

# 4. Configure environment variables (point HF_HOME to a drive with >= 25 GB free)
Copy-Item .env.example .env
$env:HF_HOME = "E:\hf_cache"
```

### Prefetch Weights, Verify Environment & Launch

```powershell
# Inspect cached vs remote model repos
python scripts/prefetch_models.py --list

# Download all required safetensors/configs to HF_HOME
python scripts/prefetch_models.py --download

# Verify GPU, PyTorch CUDA, and NVML WDDM readings -> docs/results/env.json
python scripts/env_check.py

# Launch the 6-tab Gradio 6 workbench (http://127.0.0.1:7860)
python app.py
```

### Running Benchmarks & Quality Gates

```powershell
# Inspect benchmark cell plan without touching GPU
python scripts/run_benchmark.py --config configs/benchmark_matrix.yaml --dry-run

# Run full offline benchmark matrix -> docs/results/cs3_main/
python scripts/run_benchmark.py --config configs/benchmark_matrix.yaml --offline

# Lint, format check, and unit tests (no GPU required)
ruff check .
ruff format --check .
pytest -v

# Optional GPU integration tests (requires CUDA + cached weights)
pytest -m gpu tests/integration/test_gpu_m2.py -v
```

---

## 4. Documentation & Licenses

- Detailed architecture decision & specification: [`docs/SDD.md`](docs/SDD.md)
- Empirical limitations & improvement roadmap: [`docs/limitations.md`](docs/limitations.md)
- Model licenses & safety notice: [`docs/LICENSES.md`](docs/LICENSES.md)
