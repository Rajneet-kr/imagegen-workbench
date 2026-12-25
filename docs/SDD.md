# Case Study 3: Generative AI Image Generation: System Design Document (SDD)

**Project:** `imagegen-workbench` (working name): local-first Gradio workbench for Autoencoder / GAN / Diffusion image synthesis and defect analysis
**Target machine:** Windows 11, RTX 4060 Laptop GPU (8 GB, WDDM), Python 3.12, `.venv`, repo at `E:\3rd sem DSU\DL\Case Study`
**Heritage:** successor to `genai-content-creation-studio`. Inherited patterns: contracts-first Pydantic schemas, thin UI over a services layer, YAML-driven config and thresholds, SQLite history plus JSONL mirror, exporter modules, `ruff` + `pytest`.

**Reading conventions**
- MUST = hard requirement; SHOULD = default that config may override.
- All VRAM and latency figures in this document are **design estimates**. Milestone 2 replaces them with measured values (`docs/results/vram_budget_measured.csv`).
- Package versions are compatible ranges. Lock after first install (`pip freeze > requirements.lock.txt`).

---

## 0. Design Principles, Assumptions & Top Risks

### 0.1 Principles
1. **One heavy model on the GPU at a time.** 8 GB with a ~6.8–7.2 GB usable ceiling cannot host SD 1.5 and SDXL-Turbo together. `ModelManager` is the only code allowed to move weights to or from CUDA.
2. **Engines are pure, UI is dumb.** Engines take a `GenerationRequest` and return a `GenerationResult`. Gradio handlers only translate widgets to contracts and back.
3. **Every claim is measurable.** Each tab emits numbers (latency, VRAM, PSNR/SSIM, proxy metrics) that land in SQLite and can be exported to the report.
4. **Honest baselines.** The FP32 baseline uses *vanilla* attention and TF32 *off*, otherwise Diffusers' defaults (SDPA, TF32 on convolutions) quietly optimize it and the comparison is meaningless.
5. **Failures are data.** OOMs, unsupported cells (for example SDXL-Turbo FP32) and GAN class-mapping failures are recorded as structured outcomes, not exceptions in logs.

### 0.2 Assumptions
- A recent PyTorch 2.x CUDA wheel runs on driver 610.91. PyTorch bundles its own CUDA runtime, so **do not install a CUDA toolkit**. Pick the newest wheel index on pytorch.org whose CUDA version is ≤ the driver's 13.3 (for example `cu130`; fall back to `cu128`). Verify with `torch.cuda.is_available()` in Milestone 0.
- `torch.compile`, Triton and `xformers` are **not used**. Native SDPA covers attention optimization.
- First run needs internet to fetch weights. Afterwards `HF_HUB_OFFLINE=1` works.
- Disk: allow ≈ 15–18 GB for the model cache. Set `HF_HOME` to a drive with space (for example `E:\hf_cache`) so the C: drive does not fill.

### 0.3 Top risks and mitigations

| # | Risk | Mitigation |
|---|---|---|
| R1 | `pytorch-pretrained-biggan` weight URLs (older S3 hosting) may be dead, and the package is unmaintained | **Milestone 0 spike.** Loader accepts a *local directory* (`models/biggan-deep-256/config.json` + `pytorch_model.bin`) and falls back to a vendored copy of the ~300-line generator class if the pip package breaks on the installed torch. Document the manual download. |
| R2 | SDXL-Turbo FP16 weights (~6.9 GB with both text encoders) exceed the usable ceiling | Always run with `enable_model_cpu_offload()` on this machine. Peak is bounded by the largest component (UNet). |
| R3 | SDXL VAE produces NaN/black images in FP16 | Always load `madebyollin/sdxl-vae-fp16-fix` for SDXL-Turbo. NaN guard in the engine marks the result `defect: nan_output` and retries VAE decode in FP32. |
| R4 | Laptop GPU thermal/power throttling corrupts benchmarks | Telemetry logs SM clock, temperature and power per cell. Protocol: plugged in, "Performance" power plan, cooldown between cells, median over repeats. |
| R5 | NVML per-process memory is often unavailable under WDDM | Use **device-level** `used` memory deltas plus `torch.cuda.max_memory_allocated/reserved` (section 5.3). Never rely on per-process NVML numbers. |
| R6 | Gradio 6 API drift from earlier versions | API verification checklist (Appendix B) and a 30-line component smoke script in Milestone 0. |
| R7 | Windows path with spaces (`3rd sem DSU`) breaks naive shell quoting | All paths via `pathlib.Path`; scripts quote paths; CI-style tests include a path-with-spaces fixture. |
| R8 | Model licenses | SD 1.5 (CreativeML OpenRAIL-M), SDXL-Turbo (Stability AI non-commercial research license), BigGAN (research weights). Academic use is fine; `docs/LICENSES.md` records each and the app footer states "research/educational use". |

---

## 1. System Overview & Architecture

### 1.1 Layered architecture

```
┌────────────────────────────────────────────────────────────────────────────┐
│ GRADIO 6 WORKBENCH (src/imagegen/ui/)                                      │
│  T1 Synthesis | T2 Arena | T3 Latent Explorer | T4 NVIDIA Lab |            │
│  T5 Defect Audit | T6 History & Export          [gr.Timer VRAM header]     │
└──────────────┬─────────────────────────────────────────────────────────────┘
               │ GenerationRequest / ExplorerRequest / BenchmarkRequest
┌──────────────▼─────────────────────────────────────────────────────────────┐
│ CONTROLLERS / SERVICES (src/imagegen/services/)                            │
│  SynthesisService  ArenaService  LatentService  OptimizationService        │
│  AuditService  HistoryService  ReportService                               │
└──────┬──────────────────────┬──────────────────────────┬───────────────────┘
       │                      │                          │
┌──────▼───────────┐  ┌───────▼────────────────────┐  ┌──▼─────────────────┐
│ ModelManager     │  │ TELEMETRY (telemetry/)     │  │ METRICS (metrics/) │
│ VRAM state       │  │  CudaTimer (cuda.Event)    │  │  recon: PSNR/SSIM  │
│ machine, single  │  │  NvmlSampler (thread)      │  │  proxy: Laplacian, │
│ residency, OOM   │  │  MemoryTracker             │  │  entropy, Hough,   │
│ ladder           │  └───────▲────────────────────┘  │  CLIP, OCR, divers.│
└──────┬───────────┘          │                       └──▲─────────────────┘
       │ loads/evicts         │ wraps every generate()   │
┌──────▼──────────────────────┴──────────────────────────┴───────────────────┐
│ MODEL ENGINES (src/imagegen/engines/)  — implement ImageEngine Protocol    │
│  VaeEngine (SD1.5 AutoencoderKL | sdxl-vae-fp16-fix)                       │
│  BigGanEngine (BigGAN-deep-256, truncation ψ)                              │
│  DiffusionEngine → SD15Engine | SdxlTurboEngine (schedulers, CFG, profiles)│
└──────┬─────────────────────────────────────────────────────────────────────┘
       │ GenerationResult (+TelemetrySnapshot)
┌──────▼─────────────────────────────────────────────────────────────────────┐
│ PERSISTENCE (src/imagegen/storage/)                                        │
│  SQLite (data/studio.db) + JSONL mirror + artifacts/ (PNG + embedded JSON) │
│  exporters/ → Markdown | CSV | PNG charts | ZIP bundle  → docs/results/    │
└────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Mermaid: single generation request

```mermaid
sequenceDiagram
    participant UI as Gradio handler
    participant S as SynthesisService
    participant MM as ModelManager
    participant E as Engine
    participant T as Telemetry
    participant M as Metrics
    participant DB as SQLite/artifacts
    UI->>S: GenerationRequest
    S->>MM: acquire(model_id, profile)
    alt different model resident
        MM->>MM: evict(current) → gc → empty_cache
        MM->>MM: load(model_id, profile)
    end
    MM-->>S: lease (engine, context manager)
    S->>T: start(sample NVML, reset peak stats)
    S->>E: generate(request)
    E-->>S: PIL images + raw info
    S->>T: stop → TelemetrySnapshot
    S->>M: proxy metrics (sharpness, entropy, CLIP?, OCR?)
    S->>DB: save run, telemetry, image(+PNG metadata)
    S-->>UI: GenerationResult
    Note over MM: OOM → recovery ladder (section 3.4)
```

### 1.3 Concept-to-component traceability (rubric)

| Expected outcome / concept | Where demonstrated |
|---|---|
| Latent representations, encoder-decoder compression | T3 VAE panel: latent shape and 48:1 compression ratio, channel maps, histogram, PSNR/SSIM vs noise level |
| Adversarial generation, truncation trick | T3 GAN panel: ψ sweep; T2 BigGAN column; T5 mode-collapse tagging |
| Iterative denoising, CFG | T1 steps/CFG controls; T3 diffusion seed interpolation; T4/benchmark CFG ablation |
| Attention / precision optimization | T4 profiles P0→P2 with latency and VRAM deltas |
| Hands-on PyTorch + Diffusers, local | Entire stack, offline toggle |
| Defect and limitation analysis | T5 taxonomy plus proxy metrics; benchmark defect-rate tables |
| Working application | 6-tab Gradio app |
| Results and improvements | `docs/results/` tables, charts, auto-generated `limitations.md` |

---

## 2. Repository & Directory Structure

```
Case Study/                                  # E:\3rd sem DSU\DL\Case Study
├─ pyproject.toml                            # package metadata, ruff, pytest, markers
├─ requirements.txt / requirements.lock.txt  # torch installed separately (see 2.2)
├─ README.md
├─ app.py                                    # thin entry: build services → build_app → launch
├─ .env.example                              # HF_HOME, HF_HUB_OFFLINE, STUDIO_DB_PATH
├─ configs/
│  ├─ settings.yaml                          # paths, offline flag, UI defaults, VRAM ceiling
│  ├─ models.yaml                            # model registry: repo ids, dtype, budgets, class
│  ├─ categories.yaml                        # 5 categories: prompts, BigGAN classes, defect hints
│  ├─ profiles.yaml                          # optimization profiles P0..P3 (flags)
│  ├─ benchmark_matrix.yaml                  # CLI matrix (section 6)
│  ├─ defect_taxonomy.yaml                   # defect codes, categories, descriptions
│  └─ metric_thresholds.yaml                 # proxy-metric bands, OOM ladder, tolerances
├─ src/imagegen/
│  ├─ __init__.py
│  ├─ settings.py                            # pydantic-settings; loads YAML; env override
│  ├─ logging_setup.py                       # structured logs, run_id contextvar
│  ├─ contracts/                             # Pydantic v2; imports nothing from siblings
│  │   ├─ request.py result.py telemetry.py audit.py benchmark.py enums.py
│  ├─ manager/
│  │   ├─ model_manager.py                   # state machine, lease API
│  │   ├─ loaders.py                         # per-model loader factories (DI-friendly)
│  │   ├─ oom.py                             # recovery ladder
│  │   └─ vram.py                            # cuda cleanup helpers, budget checks
│  ├─ engines/
│  │   ├─ base.py                            # ImageEngine Protocol
│  │   ├─ vae_engine.py  biggan_engine.py  diffusion_engine.py
│  │   ├─ sd15_engine.py sdxl_turbo_engine.py
│  │   └─ schedulers.py                      # DDIM / Euler a / DPM++ 2M factories
│  ├─ optimization/
│  │   ├─ profiles.py                        # apply_profile(pipe, profile) → AppliedProfile
│  │   └─ precision.py                       # TF32 flags, matmul precision, restore state
│  ├─ latent/
│  │   ├─ slerp.py  vae_ops.py  noise.py  gan_sweeps.py  diffusion_interp.py
│  ├─ telemetry/
│  │   ├─ cuda_timer.py  nvml_sampler.py  memory.py  collector.py
│  ├─ metrics/
│  │   ├─ reconstruction.py                  # PSNR, SSIM
│  │   ├─ proxies.py                         # Laplacian var, color entropy, edge density, Hough
│  │   ├─ clip_score.py                      # CLIP text-image + embedding diversity
│  │   ├─ ocr_match.py                       # optional typography exact-match
│  │   └─ aggregate.py
│  ├─ services/
│  │   ├─ synthesis.py arena.py latent.py optimization.py audit.py history.py report.py
│  ├─ storage/
│  │   ├─ db.py                              # connection, migrations (PRAGMA user_version)
│  │   ├─ repositories.py                    # RunRepo, TelemetryRepo, AuditRepo, BenchRepo
│  │   ├─ artifacts.py                       # image save + PNG tEXt metadata read/write
│  │   └─ jsonl_log.py
│  ├─ exporters/
│  │   ├─ markdown.py csv_export.py charts.py bundle.py
│  └─ ui/
│      ├─ app.py                             # build_app(services) → gr.Blocks
│      ├─ state.py  theme.py
│      ├─ components/ vram_header.py image_grid.py metric_cards.py defect_form.py
│      └─ tabs/ synthesis.py arena.py latent.py nvidia_lab.py audit.py history.py
├─ scripts/
│  ├─ prefetch_models.py                     # snapshot_download with allow_patterns
│  ├─ run_benchmark.py                       # CLI (section 6)
│  ├─ env_check.py                           # torch/CUDA/NVML/diffusers sanity
│  └─ gradio_smoke.py                        # instantiates every used component
├─ artifacts/                                # runtime images (gitignored)
├─ data/                                     # studio.db, reference_images/ (gitignored)
├─ docs/
│  ├─ results/                               # benchmark tables/charts (committed)
│  ├─ LICENSES.md  SDD.md  limitations.md
└─ tests/
   ├─ unit/ integration/ fixtures/ conftest.py
```

### 2.1 Module rules
- `contracts/` depends on nothing. `metrics/`, `latent/` and `telemetry/` never import `manager/` or `engines/` (pure functions on tensors or images).
- Only `manager/` may call `.to("cuda")`, `.to("cpu")`, `enable_model_cpu_offload()` or `empty_cache()`. A custom `ruff` banned-API rule or a grep test enforces this outside `manager/` and `optimization/`.
- `ui/` imports services only.

### 2.2 `requirements.txt` (ranges)

```text
# Install torch FIRST from the PyTorch index matching the driver, e.g.:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   (or cu128)
diffusers>=0.35
transformers>=4.50
accelerate>=1.0
safetensors>=0.4.5
huggingface_hub>=0.26
pytorch-pretrained-biggan>=0.1.1        # see risk R1; vendored fallback in engines/
gradio>=6.0,<7.0
pydantic>=2.9,<3.0
pydantic-settings>=2.6
PyYAML>=6.0.2
nvidia-ml-py>=12.0                      # imports as `pynvml`
numpy>=1.26
pillow>=10.4
scikit-image>=0.24                      # SSIM / PSNR
opencv-python-headless>=4.10            # Laplacian, Hough
pandas>=2.2
matplotlib>=3.9
rapidfuzz>=3.9                          # OCR string match
rapidocr-onnxruntime>=1.3               # optional, CPU OCR
structlog>=24.4
pytest>=8.3
pytest-cov>=5.0
ruff>=0.7
```

---

## 3. VRAM Lifecycle & `ModelManager`

### 3.1 Model registry (`configs/models.yaml`)

```yaml
models:
  vae_sd15:      {family: vae,       repo: "stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder: vae, latent_ch: 4, scale: 0.18215}
  vae_sdxl_fix:  {family: vae,       repo: "madebyollin/sdxl-vae-fp16-fix", latent_ch: 4, scale: 0.13025}
  biggan_deep_256: {family: gan,     repo: "local:models/biggan-deep-256", dim_z: 128, classes: 1000, res: 256}
  sd15:          {family: diffusion, repo: "stable-diffusion-v1-5/stable-diffusion-v1-5", native_res: 512, default_steps: 25, default_cfg: 7.5}
  sdxl_turbo:    {family: diffusion, repo: "stabilityai/sdxl-turbo", native_res: 512, default_steps: 2, default_cfg: 0.0, force_offload: true, vae_override: vae_sdxl_fix}
aux_models:
  clip: {repo: "openai/clip-vit-base-patch32", device_policy: gpu_if_headroom_else_cpu, min_headroom_mib: 1024}
```

> The original `runwayml/stable-diffusion-v1-5` repo was withdrawn; use the community mirror above or `sd-legacy/stable-diffusion-v1-5`. Confirm the repo id in Milestone 0 and pin it in `models.yaml`. Disable the safety checker (`safety_checker=None, requires_safety_checker=False`) to save ~1.2 GB and keep outputs unfiltered for defect analysis; the app footer notes this is for research use.

### 3.2 VRAM budget table (design estimates, 512×512, batch 1)

Torch allocator only. NVML device usage also includes the CUDA context (~0.3–0.5 GB) and Windows desktop usage (typically 0.5–1 GB on a laptop display GPU), which is why the ceiling is ~6.8–7.2 GB and not 8.0 GB.

| Model / profile | Weights | Activations / transient | Expected peak | Fits ceiling? | Notes |
|---|---|---|---|---|---|
| BigGAN-deep-256 FP32 / FP16 | 0.22 / 0.11 GB | 0.3–0.6 GB | ~0.6–1.0 GB | Yes | Trivial; can co-reside with CLIP |
| VAE (SD1.5 AutoencoderKL) FP16 | 0.17 GB | 0.8–1.5 GB at 512 | ~1.0–1.7 GB | Yes | Tiling for ≥768 px |
| SD 1.5 FP32, vanilla attention (P0) | ~4.3 GB (UNet 3.4 + TE 0.5 + VAE 0.33) | 1.0–2.0 GB | ~5.5–6.5 GB | **Tight** | Batch 1 only; 512 max; first to OOM |
| SD 1.5 FP16 + SDPA (P2) | ~2.1 GB | 0.5–1.0 GB | ~2.6–3.5 GB | Yes | Batch 4 feasible |
| SDXL-Turbo FP16, no offload | ~6.9 GB | 0.8 GB | ~7.7 GB | **No** | Never used |
| SDXL-Turbo FP16 + model CPU offload | UNet 5.1 GB resident at a time | 0.8–1.2 GB | ~6.0–6.5 GB | Yes (tight) | Component swaps over PCIe add latency; document it |
| SDXL-Turbo FP32 | ~13.8 GB | n/a | n/a | **No** | Benchmark cell = `unsupported_expected_oom` |
| CLIP ViT-B/32 FP16 (aux) | 0.3 GB | 0.1 GB | ~0.4 GB | Yes | CPU fallback if headroom <1 GB |

`ModelManager.budget_check(model_id, profile)` compares the estimate to `free_mib_now - safety_margin_mib (512)` using NVML and **refuses or downgrades before loading**, instead of waiting for an OOM.

### 3.3 State machine

```
            load()                 ok                      generate() lease
UNLOADED ─────────► LOADING ───────────► READY(model, profile) ──────────► BUSY
   ▲                   │ fail                 │                              │
   │                   ▼                      │ evict()/swap                 │ done
   │                 ERROR ◄──────────────────┤                              ▼
   │                   │                      ▼                            READY
   └──────── EVICTING ◄┴──────────────────────┘
              (always ends in UNLOADED, or ERROR if VRAM did not drop)
```

- `LOADING`, `EVICTING` and `BUSY` are exclusive. A single `threading.RLock` plus Gradio `queue(default_concurrency_limit=1)` serializes GPU work.
- Public API:
  - `with manager.lease(model_id, profile) as engine:` loads or swaps as needed, holds `BUSY`, and releases on exit.
  - `manager.evict()`: unconditional unload.
  - `manager.status() -> ManagerStatus` (state, model_id, profile, torch alloc/reserved MiB, NVML used/free MiB).
- The manager is constructed with **loader factories** (`dict[str, Callable[[Profile], ImageEngine]]`) so tests inject fakes (section 7).

### 3.4 Eviction protocol (exact order)

1. Mark `EVICTING`. Wait for the active lease to finish (or cancel cooperatively between denoising steps via a callback that raises `CancelledByManager`).
2. If the pipeline used offload hooks: call `pipe.maybe_free_model_hooks()` **first**. Do not call `.to("cpu")` on an offloaded pipeline.
3. Otherwise, for each component (`unet`, `text_encoder(s)`, `vae`, GAN generator): `component.to("cpu")`.
4. Clear engine-held references: schedulers' cached tensors, cached prompt embeddings, `torch.Generator` objects on CUDA, last latents.
5. `del engine, pipe`. Also drop references in Gradio state (state must hold only IDs and PIL images, never tensors).
6. `gc.collect()`.
7. `torch.cuda.synchronize(); torch.cuda.empty_cache()`; optionally `torch.cuda.ipc_collect()`.
8. **Verify**: read `torch.cuda.memory_allocated()`. If it is more than `leak_tolerance_mib` (default 150) above the pre-load baseline, run steps 6–7 once more; if still above, set `ERROR(leak_suspected)`, log which tensors survive (`gc.get_objects()` scan filtered to CUDA tensors, debug mode only) and surface a UI warning with a "Restart workbench" hint.
9. State becomes `UNLOADED`; emit a `TelemetrySnapshot` of the eviction (`stage="evict"`) for leak charting.

**Traceback pitfall:** an `OutOfMemoryError` traceback keeps frame locals (tensors) alive. Catch the error, capture the message, **leave the `except` block**, then clean up (`del`, `gc.collect()`, `empty_cache()`), then retry. Never retry inside the `except` body.

### 3.5 OOM recovery ladder (`manager/oom.py`)

On `torch.cuda.OutOfMemoryError` during `generate()` (and during load):

| Step | Action | Applies to | Recorded as |
|---|---|---|---|
| 1 | Cleanup + `empty_cache()`, retry once | all | `oom_retry` |
| 2 | Enable `vae_slicing` + `vae_tiling` | diffusion, VAE | `vae_tiling` |
| 3 | Downscale resolution: 512→448→384 (multiples of 8) | diffusion | `res_downscale:448` |
| 4 | Switch to `enable_model_cpu_offload()` | SD 1.5 | `model_cpu_offload` |
| 5 | `enable_sequential_cpu_offload()` (slow; warn about latency) | SD 1.5 / SDXL | `sequential_offload` |
| 6 | Fail with structured `GenerationResult(status="oom_failed")` | all | `oom_failed` |

Each step re-runs the budget check first. All applied degradations are listed in `GenerationResult.degradations` and displayed as a yellow badge, so they are never silent. Benchmark cells that degrade are flagged `degraded=true` and **excluded from speedup comparisons** (but kept in the table).

### 3.6 Precision/flag hygiene
`optimization/precision.py` exposes a context manager `precision_scope(profile)` that sets `torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32` and `torch.set_float32_matmul_precision(...)` for the duration of a run and **restores** previous values on exit, so one profile never leaks into the next.

---

## 4. Six-Tab Gradio Workbench Specification

**Global shell (every tab):**
- Header row: `gr.HTML` VRAM bar refreshed by `gr.Timer(2.0)` showing manager state, resident model, torch allocated/reserved MiB, NVML used/total MiB, GPU util %, temperature.
- Toggles: **Offline mode** (sets `HF_HUB_OFFLINE`/`local_files_only` for the next load), **Unload GPU** button.
- Queue: `demo.queue(default_concurrency_limit=1)` for generation events; read-only events (history filters, VRAM timer) are not queued behind generation.
- Handlers that run long are generators (`yield`) with explicit stage messages: *Budget check → Loading → Generating step i/N → Metrics → Saved*.
- State: `gr.State` holds IDs only (`last_run_id`, `last_benchmark_id`, `compare_pair`); images are loaded from `artifacts/` by ID.

### Tab 1: Synthesis Studio
- **Inputs:** `category` Dropdown (5, from `categories.yaml`); `prompt` Textbox (prefilled from a category preset Dropdown, editable); `negative_prompt`; `model` Radio (BigGAN-deep-256 / SD 1.5 / SDXL-Turbo); `profile` Dropdown (P0–P2, diffusion only); `seed` Number + 🎲 button; `steps` Slider; `cfg` Slider; `scheduler` Dropdown (DDIM / Euler a / DPM++ 2M); `truncation ψ` Slider 0.1–1.0 (visible for BigGAN only); `ImageNet class` Dropdown (visible for BigGAN, pre-mapped from category); `resolution` Dropdown (256 / 384 / 448 / 512); `num_images` Slider 1–4.
- Control visibility rules: when SDXL-Turbo is selected, CFG locks to 0.0 and steps to 1–4 (with an explanatory tooltip); when BigGAN is selected, prompt/CFG/scheduler/steps hide.
- **Outputs:** `gr.Gallery`; metric cards (`gr.HTML`): latency (ms, CUDA events), it/s, peak VRAM (MiB), degradations; collapsible JSON of the full `GenerationRequest`; "Send to Audit" and "Send to Arena" buttons.
- **Service calls:** `SynthesisService.generate(req) → GenerationResult`.
- **Concepts shown:** iterative denoising steps and CFG (diffusion), truncation (GAN), step-count collapse in distilled models (SDXL-Turbo), and the live VRAM cost of each choice.

### Tab 2: Architecture Arena
- **Inputs:** `category`, a "matched stimulus" panel, `seed`, `run_models` CheckboxGroup (VAE / BigGAN / SD 1.5 / SDXL-Turbo), reference image upload (for the VAE column), per-model settings accordion.
- **Matched-stimulus rule:** the prompt drives diffusion; the **ImageNet class** from `categories.yaml` drives BigGAN; the VAE column takes the reference image (default: a category exemplar, or the SD 1.5 result if "use diffusion output" is ticked). The panel states the mapping, so the comparison is transparent.
- **Honest VAE column:** an autoencoder alone is not a text-to-image generator. The column shows three sub-images: (a) reconstruction of the reference, (b) decode of a **prior sample** `z ~ N(0, I)` (expected: noisy texture/blob, demonstrating that the latent has no learned generative prior), (c) decode of reference latent + noise. This is a deliberate teaching result, not a bug.
- **Execution:** `ArenaService.run(...)` evicts and loads models sequentially (`gr.Progress`), generating each, then runs CLIP score (if enabled), sharpness and latency on all.
- **Outputs:** 4-column grid with captions; comparison `gr.Dataframe` (model, latency ms, peak VRAM, sharpness, color entropy, CLIP score, native resolution, params); "Tag defects" buttons linking to Tab 5.
- **Concepts:** compression vs adversarial vs iterative generation, class-conditional vs text-conditional control.

### Tab 3: Latent Space Explorer (three sub-tabs)

**3a. Autoencoder**
- Inputs: image upload or sample, VAE choice (SD1.5 / SDXL-fix), `use latent mean vs sample` toggle, noise σ Slider (0–2, multiple of latent std), SLERP partner image + `t` Slider and N-step strip.
- Outputs: original / reconstruction / difference heatmap; **latent facts card** (shape 4×64×64 vs pixel 3×512×512 → 16,384 vs 786,432 values = 48:1); 4 latent-channel maps; latent histogram vs N(0,1) overlay; PSNR / SSIM; **PSNR-SSIM vs σ curve** (`gr.LinePlot` or matplotlib `gr.Plot`) from a sweep of ~8 σ values; SLERP strip with PSNR-to-endpoints annotations.
- Service: `LatentService.vae_roundtrip(...)`, `.vae_noise_sweep(...)`, `.vae_slerp(...)`.

**3b. GAN**
- Inputs: ImageNet class (searchable Dropdown), seed, ψ range (min, max, k points, default 0.2–1.0 × 6), second seed/class for interpolation, `n_interp` Slider.
- Outputs: **truncation sweep strip** (same z, increasing ψ) plus a **diversity vs fidelity chart** (x: ψ; y1: CLIP-embedding mean pairwise distance over 8 seeds = diversity; y2: Laplacian sharpness/CLIP class-prompt score = fidelity proxy); **seed interpolation strip** (SLERP in z, fixed class) and **class interpolation strip** (linear in class embedding).
- Concepts: truncation trick trade-off, smoothness of the GAN latent manifold, mode collapse at low ψ (repeated near-identical samples).

**3c. Diffusion**
- Inputs: prompt, two seeds, `n_steps_interp`, scheduler **restricted to deterministic ones** (DDIM default; Euler a offered with a warning), steps, CFG.
- Method: SLERP between two initial noise latents `x_T^a`, `x_T^b` (shape 4×H/8×W/8), pass as `latents=` to the pipeline for each interpolation point.
- Outputs: interpolation strip, per-frame LPIPS-free smoothness metric (CLIP-embedding cosine between neighbouring frames), and an **Euler-a vs DDIM comparison** to show why stochastic samplers break latent interpolation.
- Optional: CFG sweep strip at fixed seed (1, 3, 5, 7.5, 10, 15) with sharpness/saturation readout.

### Tab 4: NVIDIA Optimization Lab
- **Inputs:** model (SD 1.5 default; BigGAN and SDXL-Turbo limited per the support matrix), profile checklist (P0, P1, P2, optional P1b "FP32+TF32 only"), prompt (category preset), steps, resolution, batch size, `warmup` (default 2), `repeats` (default 5), "cooldown seconds" (default 20).
- **Profiles (cumulative, one change at a time):**

| ID | Name | Precision | TF32 | Attention | VAE slicing/tiling | Offload |
|---|---|---|---|---|---|---|
| P0 | Baseline FP32 | FP32 | **off** (matmul + cudnn) | **vanilla** `AttnProcessor` | off | off |
| P1b | FP32 + TF32 (ablation) | FP32 | on | vanilla | off | off |
| P1 | FP16 + TF32 | FP16 | on | vanilla | off | off |
| P2 | FP16 + SDPA + VAE slicing | FP16 | on | **SDPA** (`AttnProcessor2_0`) | slicing on (tiling optional) | off |
| P3 | P2 + model CPU offload | FP16 | on | SDPA | on | on (SDXL-Turbo default) |

  Note for the report: TF32 only accelerates FP32 matmuls/convs on Ampere+ tensor cores. In P1 the speedup over P0 is overwhelmingly from FP16, not TF32. P1b exists to isolate TF32's separate contribution.
- **Support matrix:** SDXL-Turbo P0/P1b/P1 → `unsupported_expected_oom` (shown greyed with reason); BigGAN supports P0 (FP32) and P1 (FP16) only (no SDPA or VAE stages; shown "n/a"). VAE slicing's benefit is mainly visible at batch ≥ 2 or resolution ≥ 768, so the lab offers a "memory stress" toggle (batch 2 at 640×640, ceiling-aware) and the results note when the effect is negligible at 512 batch 1.
- **Outputs:** results `gr.Dataframe` (profile, median latency ms, IQR, it/s, peak torch alloc MiB, peak NVML device used MiB, speedup vs P0, VRAM delta vs P0, clock/temperature/power summary, throttle flag); grouped bar charts (latency, peak VRAM, speedup); image-parity panel (same seed across profiles + SSIM vs P0 output, to show FP16 does not meaningfully change the image); Export buttons (CSV, PNG chart, Markdown snippet).
- **Backend:** `OptimizationService.run_matrix(...)` is a generator using the same `BenchmarkRunner` as the CLI (section 6), so the UI and the CLI cannot disagree.

### Tab 5: Defect & Limitation Audit
- **Inputs:** run picker (from history or "Send to Audit"), or image upload with prompt/category/model metadata.
- **Automated proxy metrics (computed on demand, stored in `DefectAuditRecord.proxies`):**
  - **Laplacian variance** (sharpness/blur) with per-category bands.
  - **Color entropy** (Shannon entropy of the joint 8×8×8 RGB histogram) and saturation stats (flat or over-saturated outputs).
  - **Edge density** and **Hough line dominance** (fraction of line pixels in the top-2 orientations; for architecture: straight lines/verticals should dominate; low value flags warped geometry).
  - **CLIP score** (prompt ↔ image cosine, ViT-B/32) for attribute binding and overall alignment; **per-attribute CLIP** using sub-prompts ("a red cube", "a blue sphere") to expose colour bleeding.
  - **OCR exact-match rate** (optional, `rapidocr`): target strings from `categories.yaml` for typography prompts vs OCR text, normalized Levenshtein ratio (`rapidfuzz`).
  - **NaN/black/constant image guard.**
- **Manual structured tagging (`defect_taxonomy.yaml`):**

| Category | Codes (examples) |
|---|---|
| Anatomy | `extra_fingers`, `fused_fingers`, `asymmetric_eyes`, `melted_face`, `uncanny_skin` |
| Geometry | `bent_lines`, `inconsistent_perspective`, `broken_symmetry`, `impossible_structure` |
| Typography | `garbled_glyphs`, `wrong_text`, `missing_text`, `mirrored_text` |
| Attribute binding | `color_bleed`, `wrong_count`, `merged_objects`, `missing_object`, `wrong_spatial_relation` |
| Mode collapse / artifacts | `repeated_samples`, `checkerboard`, `blob_texture`, `class_leakage`, `over_smoothing`, `oversaturation` |

  UI: `gr.CheckboxGroup` per category, severity Radio (1–3), free-text note, "Save audit" button. Auto-suggestions: if a proxy crosses its threshold, the matching code is pre-ticked as *suggested* (not saved until the user confirms).
- **Outputs:** annotated image, proxy-metric table with pass/warn/fail chips (bands in `metric_thresholds.yaml`), per-category defect counts (`gr.BarPlot`), and an auto-generated **limitations paragraph** draft for the selected model/category (template-based from the tag statistics, never free LLM text).
- **Concepts:** model limitations and generation defects as a measurable, per-architecture phenomenon.

### Tab 6: History, Diff & Report Export
- **Filters:** category, model, profile, date range, seed, defect code, status (ok / degraded / oom_failed). `gr.Dataframe` list with thumbnail column; row select opens detail (request JSON, telemetry, audit).
- **Diff viewer:** select two runs → `gr.ImageSlider` (or a two-column fallback if the component differs in the installed Gradio) plus a metric-delta table (latency, VRAM, sharpness, CLIP, SSIM between the two images) and a changed-parameters diff (which fields differ).
- **Report bundle (one click):** `ReportService.export(filter | run_ids | benchmark_id)` creates `docs/results/bundle_<timestamp>/` with `report.md`, `runs.csv`, `telemetry.csv`, `defects.csv`, `benchmark_cells.csv`, charts (`*.png`), image contact sheets per category, `limitations.md`, and a `.zip`. `DownloadButton` serves the zip. `report.md` follows the structure: Objective → Setup → Models → Optimization results → Latent-space findings → Defect analysis → Limitations → Improvements → Reproducibility.
- **Reproduce button:** re-runs a selected historical request with identical parameters and compares the new image against the stored one (pixel-identical or SSIM), reporting determinism.

---

## 5. Data Schemas & Persistence

### 5.1 Pydantic v2 contracts (`contracts/`)

```python
from datetime import datetime
from enum import StrEnum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class ModelId(StrEnum):
    VAE_SD15 = "vae_sd15"; VAE_SDXL_FIX = "vae_sdxl_fix"
    BIGGAN_DEEP_256 = "biggan_deep_256"; SD15 = "sd15"; SDXL_TURBO = "sdxl_turbo"

class Category(StrEnum):
    PORTRAIT = "portrait"; ARCHITECTURE = "architecture"; TYPOGRAPHY = "typography"
    MULTI_OBJECT = "multi_object"; WILDLIFE_LANDSCAPE = "wildlife_landscape"

class ProfileId(StrEnum):
    P0 = "P0"; P1B = "P1b"; P1 = "P1"; P2 = "P2"; P3 = "P3"

class SchedulerId(StrEnum):
    DDIM = "ddim"; EULER_A = "euler_a"; DPMPP_2M = "dpmpp_2m"

class Base(BaseModel):
    model_config = ConfigDict(extra="forbid")

class GenerationRequest(Base):
    request_id: str
    category: Category
    model_id: ModelId
    profile: ProfileId = ProfileId.P2
    prompt: str | None = None              # diffusion
    negative_prompt: str | None = None
    imagenet_class: str | int | None = None  # BigGAN (name or index)
    truncation: float = Field(0.5, ge=0.1, le=1.0)
    seed: int = 42
    steps: int = Field(25, ge=1, le=100)
    cfg: float = Field(7.5, ge=0.0, le=20.0)
    scheduler: SchedulerId = SchedulerId.DPMPP_2M
    width: int = Field(512, ge=256, le=768, multiple_of=8)
    height: int = Field(512, ge=256, le=768, multiple_of=8)
    num_images: int = Field(1, ge=1, le=4)
    init_latents_ref: str | None = None    # artifact path for interpolation endpoints
    offline: bool = False
    compute_clip: bool = True
    compute_ocr: bool = False

class TelemetrySnapshot(Base):
    stage: Literal["load", "generate", "decode", "evict", "idle"]
    latency_ms: float | None            # cuda.Event elapsed (GPU kernels)
    wall_ms: float                      # perf_counter (includes CPU/offload/PCIe)
    it_per_s: float | None
    torch_alloc_peak_mib: float
    torch_reserved_peak_mib: float
    nvml_used_peak_mib: float           # device-level
    nvml_used_baseline_mib: float
    nvml_vram_delta_mib: float          # peak - baseline
    gpu_util_mean_pct: float | None; gpu_util_max_pct: float | None
    sm_clock_mhz_mean: float | None; temp_c_max: float | None; power_w_mean: float | None
    throttle_suspected: bool = False
    torch_version: str; cuda_version: str; driver_version: str; gpu_name: str
    sampled_at: datetime

class AppliedProfile(Base):
    profile: ProfileId
    dtype: Literal["fp32", "fp16", "bf16"]
    tf32_matmul: bool; tf32_cudnn: bool
    attention: Literal["vanilla", "sdpa"]
    vae_slicing: bool; vae_tiling: bool
    cpu_offload: Literal["none", "model", "sequential"]

class GenerationResult(Base):
    run_id: str
    request: GenerationRequest
    status: Literal["ok", "degraded", "oom_failed", "error", "unsupported"]
    degradations: list[str] = []
    applied_profile: AppliedProfile | None
    effective_width: int; effective_height: int; effective_steps: int
    image_paths: list[str]
    telemetry: TelemetrySnapshot | None
    proxies: dict[str, float] = {}       # sharpness_lapvar, color_entropy, clip_score, ocr_ratio...
    error: str | None = None
    created_at: datetime
    prompt_hash: str                     # sha256(model, profile, prompt, seed, steps, cfg, sched, res)
    library_versions: dict[str, str]

class DefectAuditRecord(Base):
    audit_id: str; run_id: str; image_path: str
    category: Category; model_id: ModelId
    defect_codes: list[str]; severity: Literal[0, 1, 2, 3]   # 0 = no defect
    suggested_codes: list[str] = []      # auto-suggested, unconfirmed
    proxies: dict[str, float]
    proxy_flags: dict[str, Literal["pass", "warn", "fail"]]
    notes: str = ""
    auditor: str = "manual"
    created_at: datetime

class BenchmarkCell(Base):
    benchmark_id: str; cell_id: str
    category: Category; model_id: ModelId; profile: ProfileId
    prompt_id: str; seed: int; steps: int; cfg: float; resolution: int; batch_size: int
    status: Literal["ok", "degraded", "oom_failed", "unsupported", "error"]
    latencies_ms: list[float]            # timed repeats (post-warmup)
    latency_median_ms: float | None; latency_iqr_ms: float | None
    peak_torch_alloc_mib: float | None; peak_nvml_delta_mib: float | None
    speedup_vs_p0: float | None; vram_delta_vs_p0_mib: float | None
    proxies: dict[str, float]; image_path: str | None
    throttle_suspected: bool; degraded: bool
```

Additional contracts: `BenchmarkRequest`/`BenchmarkMatrixConfig` (mirrors `benchmark_matrix.yaml`), `ExplorerRequest` variants (`VaeRoundtripRequest`, `GanSweepRequest`, `DiffusionInterpRequest`), `ManagerStatus`, `ReportBundleManifest`.

### 5.2 SQLite layout (`data/studio.db`, migrations via `PRAGMA user_version`)

```sql
CREATE TABLE runs (
  run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
  category TEXT, model_id TEXT, profile TEXT, status TEXT,
  seed INTEGER, steps INTEGER, cfg REAL, scheduler TEXT, truncation REAL,
  width INTEGER, height INTEGER, prompt TEXT, imagenet_class TEXT,
  prompt_hash TEXT, request_json TEXT NOT NULL, result_json TEXT NOT NULL,
  degradations TEXT, error TEXT
);
CREATE TABLE images (
  image_id TEXT PRIMARY KEY, run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
  idx INTEGER, path TEXT NOT NULL, sha256 TEXT, width INTEGER, height INTEGER
);
CREATE TABLE telemetry (
  run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE, stage TEXT,
  latency_ms REAL, wall_ms REAL, torch_alloc_peak_mib REAL, nvml_used_peak_mib REAL,
  nvml_vram_delta_mib REAL, gpu_util_mean_pct REAL, sm_clock_mhz_mean REAL,
  temp_c_max REAL, power_w_mean REAL, throttle_suspected INTEGER, json TEXT
);
CREATE TABLE proxies (run_id TEXT, image_id TEXT, name TEXT, value REAL, PRIMARY KEY (image_id, name));
CREATE TABLE defect_audits (
  audit_id TEXT PRIMARY KEY, run_id TEXT, image_id TEXT, category TEXT, model_id TEXT,
  severity INTEGER, notes TEXT, created_at TEXT
);
CREATE TABLE defect_tags (audit_id TEXT REFERENCES defect_audits(audit_id) ON DELETE CASCADE, code TEXT, confirmed INTEGER);
CREATE TABLE benchmark_runs (benchmark_id TEXT PRIMARY KEY, created_at TEXT, config_yaml TEXT, git_commit TEXT, env_json TEXT);
CREATE TABLE benchmark_cells (cell_id TEXT PRIMARY KEY, benchmark_id TEXT REFERENCES benchmark_runs, json TEXT,
  category TEXT, model_id TEXT, profile TEXT, status TEXT, latency_median_ms REAL, peak_nvml_delta_mib REAL, speedup_vs_p0 REAL);
CREATE INDEX idx_runs_filters ON runs(category, model_id, profile, created_at);
CREATE INDEX idx_tags_code ON defect_tags(code);
```

Hot columns are denormalized for fast filtering in Tab 6; the full contract JSON is stored alongside for lossless export.

### 5.3 Artifacts and reproducibility
- Images: `artifacts/images/<yyyy-mm>/<run_id>_<idx>.png`, with the request JSON embedded as PNG `tEXt` chunk `imagegen.request`. Any image is therefore self-describing and re-runnable.
- JSONL mirror: `artifacts/logs/runs.jsonl`, `benchmarks.jsonl` (append-only).
- Environment fingerprint per run: Python, torch, CUDA, diffusers, transformers, driver, GPU name, TF32/matmul flags, git commit.
- Seeds: diffusion uses `torch.Generator(device="cuda").manual_seed(seed)`; BigGAN uses a NumPy `RandomState(seed)` via `truncated_noise_sample`. Docs state that bitwise determinism holds only for the same GPU, driver and library versions, and the reproduce button reports SSIM when not bit-identical.
- **Telemetry methodology (MUST):**
  - GPU latency: `torch.cuda.Event(enable_timing=True)` start/end around the denoising loop and VAE decode, `torch.cuda.synchronize()` before reading. Also record wall time (includes offload/PCIe/CPU).
  - Peak memory: `torch.cuda.reset_peak_memory_stats()` before; `max_memory_allocated/reserved` after.
  - Device memory: NVML `nvmlDeviceGetMemoryInfo` sampled by a 50 ms background thread; report `peak_used − baseline_used`. Per-process NVML values are not used (R5).
  - Warm-up runs are excluded from timing (CUDA context, cuDNN autotune, first-call kernel loads).
  - Optional `torch.backends.cudnn.benchmark = False` for determinism; document the choice.

---

## 6. Reproducible CLI Benchmark Matrix (`scripts/run_benchmark.py`)

### 6.1 Config (`configs/benchmark_matrix.yaml`)

```yaml
benchmark:
  name: "cs3_main"
  seeds: [42, 1234]
  prompts_per_category: 2            # first N from categories.yaml
  resolution: 512
  batch_size: 1
  quality_pass:                       # generates images + proxy metrics + CLIP
    enabled: true
    models: [biggan_deep_256, sd15, sdxl_turbo]
    profiles: {sd15: [P2], sdxl_turbo: [P3], biggan_deep_256: [P1]}
    steps: {sd15: 25, sdxl_turbo: 2}
    cfg:   {sd15: 7.5, sdxl_turbo: 0.0}
    scheduler: {sd15: dpmpp_2m}
    truncation: 0.6
  latency_pass:                       # isolated timing protocol
    enabled: true
    category: architecture            # one fixed prompt, one fixed seed
    models: [sd15, biggan_deep_256, sdxl_turbo]
    profiles: {sd15: [P0, P1b, P1, P2], biggan_deep_256: [P0, P1], sdxl_turbo: [P2, P3]}
    warmup: 2
    repeats: 5
    cooldown_s: 20
    steps: {sd15: 25, sdxl_turbo: 2}
  ablations:                          # optional, flag-controlled
    cfg_sweep:      {model: sd15, values: [1, 3, 5, 7.5, 10, 15], category: wildlife_landscape}
    scheduler_cmp:  {model: sd15, schedulers: [ddim, euler_a, dpmpp_2m], steps: [10, 20, 30]}
    truncation_sweep: {model: biggan_deep_256, psi: [0.2, 0.4, 0.6, 0.8, 1.0], samples_per_psi: 8}
    step_sweep_turbo: {model: sdxl_turbo, steps: [1, 2, 4]}
  vae_pass: {enabled: true, noise_sigmas: [0, 0.1, 0.25, 0.5, 1.0, 1.5], images: 5}
  output_dir: docs/results/cs3_main
  fail_fast: false
```

### 6.2 Execution protocol
1. `env_check` fingerprint → `env.json`; abort with a message if CUDA unavailable or free VRAM < 6 GB (override `--force`).
2. **Cell ordering minimizes model swaps:** group by (model, profile) → run all cells → evict once. This keeps total wall time practical (model loads cost 10–40 s).
3. **Quality pass** and **latency pass are separate** so metric computation (CLIP/OCR) never contaminates timings. The latency pass runs with no other GPU consumers (CLIP forced to CPU or unloaded).
4. Per latency cell: apply profile → warm-up × 2 → `repeats` timed runs → median/IQR → cooldown. If SM clock drops > 15% from the first repeat or temperature exceeds the configured limit → `throttle_suspected=true` and one automatic re-run after a longer cooldown.
5. Unsupported cells emit `status=unsupported` rows (never silently dropped). Degraded cells (OOM ladder) are flagged and excluded from speedup stats.
6. Resume support: `--resume <benchmark_id>` skips completed `cell_id`s (`cell_id = sha1(model|profile|prompt_id|seed|steps|cfg|res)`).
7. Determinism: fixed seeds, fixed prompts in YAML, `cudnn.benchmark=False`, versions pinned in `env.json`.

### 6.3 Outputs (`docs/results/<name>/`)
- `env.json`, `config_snapshot.yaml`
- Tables (CSV + Markdown): `latency_by_profile`, `vram_by_profile`, `speedup_vs_p0`, `quality_proxies_by_model_category`, `clip_by_model_category`, `defect_suggestions_by_model_category`, `vae_psnr_ssim_vs_sigma`, `truncation_diversity_fidelity`, `cfg_sweep_metrics`, `scheduler_comparison`
- Charts (PNG, 200 dpi, consistent style): grouped latency bars with IQR error bars, peak-VRAM bars with the 8 GB line and the ~7 GB usable line drawn, speedup chart, model × category heatmap of CLIP score and of sharpness, ψ diversity/fidelity curve, PSNR/SSIM vs σ curve
- `contact_sheets/<category>.png` (rows = models, columns = seeds/prompts) with captions
- `summary.md` (auto-written with measured numbers and a "claims supported by data" section) and `limitations.md`

CLI: `python scripts/run_benchmark.py --config configs/benchmark_matrix.yaml [--only latency|quality|vae|ablations] [--resume ID] [--offline] [--dry-run]`. `--dry-run` prints the cell plan, estimated runtime and skipped/unsupported cells without touching the GPU.

### 6.4 Category definitions (`configs/categories.yaml` shape)

```yaml
portrait:
  title: "Photorealistic human portraits"
  stresses: [anatomy, hands, eyes, skin_texture]
  prompts:
    - id: portrait_01
      text: "studio portrait photo of an elderly fisherman, weathered skin, natural light, 85mm lens"
    - id: portrait_02
      text: "close-up portrait of a young woman holding a coffee cup with both hands, shallow depth of field"
  negative: "cartoon, painting, deformed, extra fingers"
  biggan: {classes: ["groom, bridegroom", "scuba diver", "ballplayer"], expected: weak,
           note: "ImageNet has no person class; BigGAN portraits are an expected failure case"}
  checks: [laplacian, clip, face_symmetry_manual]
architecture:
  prompts: ["wide-angle photo of a symmetrical modern atrium with a glass ceiling and straight marble columns", "interior of a library with perspective-aligned bookshelves"]
  biggan: {classes: ["palace", "church", "library", "monastery"], expected: moderate}
  checks: [hough_dominance, laplacian, clip]
typography:
  prompts:
    - {id: typo_01, text: 'a storefront sign that reads "OPEN 24 HOURS" in red neon letters', target_text: ["OPEN 24 HOURS"]}
    - {id: typo_02, text: 'a street sign that says "MAIN STREET" on a pole', target_text: ["MAIN STREET"]}
  biggan: {classes: ["street sign", "book jacket"], expected: fails_text, note: "BigGAN produces sign-like textures with pseudo-glyphs"}
  checks: [ocr_match, laplacian, clip]
multi_object:
  prompts:
    - {id: multi_01, text: "a red cube on the left, a blue sphere in the middle and a green pyramid on the right, on a white table",
       attributes: [["red", "cube"], ["blue", "sphere"], ["green", "pyramid"]], count: 3}
    - {id: multi_02, text: "three yellow rubber ducks and two black cats on a wooden floor", count_hint: {duck: 3, cat: 2}}
  biggan: {classes: ["dining table", "park bench"], expected: unsupported, note: "class-conditional, cannot compose objects"}
  checks: [attribute_clip, count_manual, clip]
wildlife_landscape:
  prompts: ["a tiger resting in tall grass at golden hour, detailed fur", "misty mountain valley with a lake at sunrise, wide angle landscape photo"]
  biggan: {classes: ["tiger", "monarch butterfly", "alp", "valley", "lakeside"], expected: strong}
  checks: [laplacian, color_entropy, clip]
```

Each category stores `expected_difficulty` per model, so the final report can test the hypothesis "BigGAN is strongest on wildlife/landscape and weakest on portraits, typography and multi-object" against measured data instead of asserting it.

---

## 7. Testing & Verification Strategy

### 7.1 Tooling
`pytest` with markers `unit` (default, no GPU, no downloads), `gpu` (needs CUDA and cached weights, auto-skipped otherwise), `slow`. `ruff check` + `ruff format --check`. Coverage target ≥ 85% for `manager/`, `metrics/`, `latent/`, `optimization/`, `storage/`.

```toml
# pyproject.toml (excerpt)
[tool.ruff]
line-length = 100
target-version = "py312"
[tool.ruff.lint]
select = ["E","F","I","UP","B","SIM","PL","RUF","S","PTH"]
[tool.ruff.lint.per-file-ignores]
"tests/*" = ["S101","PLR2004"]
[tool.pytest.ini_options]
markers = ["gpu: requires CUDA + cached weights", "slow: long-running"]
addopts = "-q -m 'not gpu and not slow'"
```

### 7.2 Unit tests (mocked, fast)

| Area | Cases |
|---|---|
| Contracts | extras forbidden; size multiple-of-8; ψ range; `prompt_hash` stable and sensitive to every parameter |
| Config | YAML loads into typed models; category files reference valid ImageNet names; BigGAN class-name → index resolves for every listed class (name-table test, no weights needed) |
| `ModelManager` (fake loaders returning stub engines with a fake "VRAM counter") | state transitions; swap evicts previous before loading new; leases are exclusive; eviction on exception; `ERROR(leak_suspected)` when fake counter does not fall; budget check refuses oversized load; cancel between steps |
| OOM ladder | fake engine raises `OutOfMemoryError` N times → expected degradation sequence; degradations recorded; `oom_failed` after the last step; cleanup runs **outside** the except block (assert via call order) |
| Profiles | `apply_profile` on a **fake pipeline** sets the expected flags (dtype, attention processor name, slicing, offload); `precision_scope` restores global flags on exit and on exception |
| Telemetry | `CudaTimer` falls back to `perf_counter` when CUDA is unavailable; `NvmlSampler` aggregates peak/mean from a fake NVML backend; baseline-delta math |
| Metrics | PSNR is ∞/large for identical images and decreases with noise; SSIM = 1 for identical; Laplacian variance of blurred < sharp; color entropy of a flat image ≈ 0, of noise high; Hough dominance high for a synthetic grid, low for noise; CLIP wrapper mocked; OCR ratio on known strings |
| Latent | SLERP endpoints equal inputs; constant-norm along the path for equal-norm endpoints; handles near-parallel vectors (fallback to lerp); N(0,1) noise injection scale; compression-ratio calculation |
| Storage | migrations idempotent; request/result round-trip; PNG `tEXt` metadata round-trip; JSONL line count equals DB rows; filter queries |
| Benchmark runner | matrix expansion count, ordering minimizes swaps, `unsupported` cells emitted, resume skips done cells, `--dry-run` touches no GPU (fake manager asserts) |
| Exporters | Markdown contains all report headings; CSV columns match contracts; zip manifest lists every artifact |
| UI wiring | `build_app(fake_services)` constructs; every tab handler returns the arity declared in its `outputs` (catches the commonest Gradio bug); visibility rules (BigGAN hides CFG, SDXL-Turbo locks CFG=0) |

**Fakes (`tests/fixtures/`):** `FakeDiffusionPipeline` (callable returning deterministic PIL images, exposes `enable_*` flags and `set_attn_processor`), `FakeBigGAN`, `FakeVAE`, `FakeNvml`, `FakeCuda` (alloc counters). Engines depend on the `ImageEngine` / pipeline Protocols so these drop in without monkeypatch hacks.

### 7.3 GPU integration tests (`@pytest.mark.gpu`)
1. **Env check:** CUDA available; device name contains "4060"; free VRAM ≥ 6 GB.
2. **1-step smoke per model:** SD 1.5 at 1–2 steps/256 px; SDXL-Turbo 1 step; BigGAN single sample; VAE roundtrip. Assert image shape, non-constant, no NaN, telemetry populated.
3. **VRAM leak test:** baseline `memory_allocated`; loop 5 × (load → generate → evict) for each model; assert post-evict allocated within 150 MiB of baseline and reserved (after `empty_cache`) within 300 MiB; assert monotonic non-growth over iterations.
4. **Swap test:** SD 1.5 → SDXL-Turbo → BigGAN → SD 1.5; only one model resident at every checkpoint (check manager + NVML).
5. **SDXL-Turbo fits:** with offload profile, peak NVML used < 7.2 GB.
6. **OOM injection:** allocate a filler tensor to leave <1 GB free, request SD 1.5 P0 → ladder engages and returns `degraded` or `oom_failed`, never crashes the process.
7. **Offline mode:** with `HF_HUB_OFFLINE=1`, loads succeed from cache and fail with a clear message if a file is missing (no network attempt).
8. **Determinism:** same request twice → identical image hash (or SSIM > 0.999; report which).
9. **Profile parity:** P0 vs P2 output SSIM > 0.9 on the same seed (sanity that optimizations do not change content).
10. **Benchmark smoke:** `run_benchmark.py --config tests/fixtures/bench_tiny.yaml` (1 prompt, 1 seed, 1 step) completes and writes all CSV/PNG outputs.

### 7.4 Quality gates (per milestone)
`ruff check .` and `ruff format --check .` clean; `pytest` green; the milestone's acceptance checklist in section 8 satisfied; `scripts/env_check.py` output committed to `docs/results/env.json` after Milestone 0.

---

## 8. Phased Implementation Roadmap

Each milestone ends with a runnable state and explicit acceptance checks, so it can be handed to the coding agent one at a time.

### Milestone 0: Environment, spikes & skeleton (≈ 0.5 day)
- Create `.venv` (Python 3.12), install torch CUDA wheel + requirements, `pyproject.toml`, ruff/pytest config, empty package layout, `scripts/env_check.py`, `scripts/gradio_smoke.py`.
- **Spikes (decisions recorded in `docs/SDD.md`):** (a) BigGAN weights load via pip package vs local dir vs vendored class; (b) exact SD 1.5 repo id; (c) Gradio 6 API checklist (Appendix B); (d) NVML works under WDDM.
- `scripts/prefetch_models.py` downloads weights with `allow_patterns` (safetensors, fp16 variants where applicable; plus SD 1.5 fp32 for P0).
- **Accept:** `env_check` prints GPU/driver/torch/CUDA OK; `pytest` runs (placeholder test) and `ruff` is clean; each model loads once manually; spike notes written.

### Milestone 1: Contracts, config, telemetry, ModelManager, storage (≈ 1.5 days)
- Implement `contracts/`, YAML config loading, `telemetry/`, `manager/` (state machine, eviction, OOM ladder, budget check), `optimization/precision.py`, `storage/`.
- Full unit suite for these modules with fakes.
- **Accept:** all unit tests green; a scripted demo loads/evicts a dummy `nn.Module` on CUDA and proves allocated memory returns to baseline; DB migrations create schema; telemetry captures a synthetic CUDA workload with plausible numbers.

### Milestone 2: Engines + Tab 1 + measured VRAM budget (≈ 2 days)
- `VaeEngine`, `BigGanEngine`, `SD15Engine`, `SdxlTurboEngine`, scheduler factory, `SynthesisService`, Tab 1 and the global VRAM header.
- Run the GPU 1-step smoke tests and leak tests; produce `vram_budget_measured.csv` (replaces section 3.2 estimates).
- **Accept:** all four models generate from Tab 1; VRAM header live; swaps verified; leak test passes; results persist to SQLite and artifacts with embedded metadata.

### Milestone 3: Architecture Arena + Latent Space Explorer (≈ 2 days)
- `latent/` (SLERP, noise, VAE ops, GAN sweeps, diffusion interpolation), `ArenaService`, `LatentService`, Tabs 2 and 3, CLIP aux model (with CPU fallback policy), diversity metric.
- **Accept:** Arena shows matched comparison with the honest VAE column; VAE noise sweep chart renders PSNR/SSIM; ψ sweep and diversity/fidelity chart work; DDIM vs Euler-a interpolation comparison visible; unit tests for latent math green.

### Milestone 4: NVIDIA Optimization Lab + CLI benchmark (≈ 2 days)
- `optimization/profiles.py` (P0–P3, P1b), `BenchmarkRunner`, `OptimizationService`, `scripts/run_benchmark.py` (dry-run, resume, passes), charts/tables exporters, Tab 4.
- **Accept:** `--dry-run` plan correct; latency pass produces median/IQR with warm-up excluded; throttle detection logs clocks/temps; P0→P2 speedup and VRAM deltas exported to `docs/results/`; unsupported cells reported; UI and CLI produce identical numbers for the same config (within noise).

### Milestone 5: Defect audit, History, Diff & Report bundle (≈ 2 days)
- Proxy metrics (Laplacian, entropy, Hough, attribute CLIP, optional OCR), taxonomy YAML, `AuditService`, Tab 5, `HistoryService`, Tab 6 (filters, diff slider, reproduce button), `ReportService` and the zip bundle.
- **Accept:** auto-suggested defect codes appear and require confirmation; filters work across category/model/defect; diff viewer shows metric deltas; one click creates a complete bundle with `report.md`, CSVs, charts and contact sheets.

### Milestone 6: Full benchmark run, analysis & polish (≈ 1.5 days; optional stretch noted)
- Run the full `cs3_main` matrix on the plugged-in laptop; review results; write `limitations.md` and improvement recommendations (for example higher-resolution SDXL base, ControlNet or text-specialised models for typography, LoRA fine-tuning for portraits, IP-Adapter/layout control for multi-object scenes, quantization), README with screenshots, `docs/LICENSES.md`, final lint/test pass.
- **Stretch (rubric depth on "Autoencoders"):** train a tiny convolutional VAE on a small dataset (for example CIFAR-10, ~5–10 min on the 4060) in `scripts/train_tiny_vae.py`, so Tab 3a can also show a *true* VAE prior sampling (`z ~ N(0,I)`) next to the pretrained KL-VAE's non-generative behaviour. This directly demonstrates the KL-regularization / reconstruction trade-off.
- **Accept:** `docs/results/cs3_main/` committed with all tables/charts; `summary.md` claims each reference a table; `pytest`, `ruff` clean; fresh-clone setup instructions verified.

**Indicative total:** ~11–12 focused working days; Milestones 3 to 5 are partially parallelizable once Milestone 2 is complete.

---

## Appendix A: Key Technical Notes for the Implementing Agent

1. **SDXL-Turbo:** `guidance_scale=0.0`, `num_inference_steps` 1–4, native 512×512, always use `madebyollin/sdxl-vae-fp16-fix`, call `enable_model_cpu_offload()` (never also `.to("cuda")`).
2. **Honest FP32 baseline:** set `pipe.unet.set_attn_processor(AttnProcessor())` (vanilla) for P0/P1b/P1, `AttnProcessor2_0()` for P2/P3; TF32 flags per profile through `precision_scope`.
3. **Deterministic interpolation:** pass `latents=` to the pipeline and use DDIM (η = 0); stochastic samplers (Euler a) re-inject noise and break smooth interpolation (a feature of the experiment).
4. **BigGAN:** `dim_z=128`; noise via truncated normal at the chosen ψ (`truncated_noise_sample`), class vector one-hot (or soft mixture for class interpolation), model call takes `(z, class_vector, truncation)`. Output range [-1, 1] → rescale to [0, 255].
5. **VAE:** encode with `vae.encode(x).latent_dist`, use `.mean` for deterministic reconstruction or `.sample()` for stochastic, multiply by `scaling_factor` before use as a diffusion latent, divide before decode. Inputs normalized to [-1, 1].
6. **NaN guard:** after decode, `torch.isfinite(img).all()`; on failure retry the decode in FP32 and tag `nan_output`.
7. **Gradio state:** never put tensors or pipelines in `gr.State`; keep IDs only.
8. **Logging:** every generation logs `run_id`, model, profile, seed, resolved flags, degradations, free VRAM before/after.
9. **Disk hygiene:** `HF_HOME` on `E:`; `prefetch_models.py --list` prints sizes before downloading.

## Appendix B: Gradio 6 API Verification Checklist (do in Milestone 0)
Confirm in the installed version, via `scripts/gradio_smoke.py`: where `theme`/`css` are accepted (`Blocks()` vs `launch()`); `gr.Timer` and `.tick` wiring; `gr.Gallery` params; `gr.Dataframe` parameters and Styler support; `gr.ImageSlider` availability (else two-image fallback); `gr.LinePlot`/`gr.BarPlot` argument names; `gr.DownloadButton` behaviour with file paths; `gr.Progress` inside generators; `queue(default_concurrency_limit=...)`. Where a name differs, change only the call site; contracts, services and engines stay untouched.

---

## Milestone 0 Spike Decisions

Recorded on 2026-12-21 against `.venv` (Python 3.12.10, Windows 11, RTX 4060 Laptop GPU, driver 610.91):

- **PyTorch CUDA wheel:** `torch==2.14.1+cu130` and `torchvision==0.29.1+cu130` installed cleanly from the `cu130` wheel index (`CUDA=13.0`, `cuDNN=92400`, `SM 8.9`, `8187.5 MiB` reported by `torch`). No `cu128` fallback, system CUDA toolkit, Triton, or `xformers` was needed.
- **NVML under WDDM:** `nvidia-ml-py==13.620.70` (`pynvml`) reads device-level memory cleanly under WDDM (`total=8188.0 MiB`, baseline `used=232.0 MiB`, `free=7956.0 MiB`, `temp=43 C`). Confirms Risk R5 mitigation: track device-level `used` deltas + `torch.cuda.max_memory_allocated()`.
- **SD 1.5 repo ID (Spike b):** Both `stable-diffusion-v1-5/stable-diffusion-v1-5` and `sd-legacy/stable-diffusion-v1-5` resolve cleanly via `huggingface_hub` at the identical commit (`451f4fe161`, 36 files, both FP32 `*.safetensors` and `*.fp16.safetensors` present). Pin `stable-diffusion-v1-5/stable-diffusion-v1-5` in `configs/models.yaml`. Matched prefetch footprint across `sd15`, `sdxl_turbo`, `vae_sdxl_fix`, and `clip` is `13.15 GiB` in `E:\hf_cache`.
- **BigGAN loader (Spike a):** `pytorch-pretrained-biggan==0.1.1` downloads `biggan-deep-256` weights (`234.4 MB` + `715 B` config) from S3 and runs forward inference cleanly on `torch 2.14.1+cu130` (`output shape=(1, 3, 256, 256)`). However, `one_hot_from_names()` fails with `ImportError: You need to install nltk to use this function`. Decision: `BigGanEngine` will resolve class names via a static ImageNet-1k label-to-index map and call `one_hot_from_int()` (no `nltk` dependency), while retaining Risk R1 local-dir (`models/biggan-deep-256/`) fallback support.
- **Gradio 6 API (Appendix B):** Installed `gradio==6.34.0`. **Key difference:** `theme` and `css` are accepted by `Blocks.launch(...)`, **not** `gr.Blocks(...)` — pass `theme`/`css` to `launch()` in `app.py`. All other checked APIs (`gr.ImageSlider`, `gr.Timer` + `.tick`, `gr.Gallery(columns=..., object_fit=...)`, `gr.Dataframe` + pandas `Styler`, `gr.LinePlot`/`gr.BarPlot` with `x`/`y`, `gr.DownloadButton` with `Path`, `gr.Progress` in generators, and `queue(default_concurrency_limit=1)`) are present and passed instantiation checks.
