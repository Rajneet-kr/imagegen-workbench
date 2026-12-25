# Empirical Limitations & Improvement Recommendations

All quantitative claims in this document are grounded directly in the measured benchmark run [`docs/results/cs3_main/`](results/cs3_main/summary.md) executed on an **NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB WDDM)** with PyTorch `2.14.1+cu130` (`CUDA 13.0`).

---

## 1. Architecture-Specific Empirical Limitations

### 1.1 Pretrained KL-VAE (`vae_sd15`) — Non-Generative Bottleneck
- **48:1 spatial-channel compression:** Encoding 512x512 RGB (`786,432` values) to 4x64x64 (`16,384` values) acts as a perceptual compressor, not a standalone unconditional generator. Because `vae_sd15` is regularized gently alongside a diffusion UNet rather than strongly constrained to an isotropic Gaussian prior, decoding $z \sim \mathcal{N}(0, I)$ directly produces amorphous noise/textures rather than structured images.
- **Noise sensitivity (`vae_psnr_ssim_vs_sigma.csv`):** Injecting Gaussian noise $\sigma \in [0.0, 1.5]$ into encoded latents causes reconstruction fidelity to fall monotonically from `16.711 dB` PSNR / `0.3584` SSIM at $\sigma=0.0$, to `16.120 dB` / `0.2230` at $\sigma=0.25$, `13.581 dB` / `0.1142` at $\sigma=0.5$, and `8.523 dB` / `0.0437` at $\sigma=1.5$. High-frequency synthetic edges already suffer reconstruction loss even at $\sigma=0.0$.

### 1.2 BigGAN-deep (`biggan_deep_256`) — Class Conditioning & Composition Blindness
- **Fastest throughput, weakest open-prompt alignment:** With single-pass inference (`42.71 ms` P0 / `39.19 ms` P1 in `latency_by_profile.csv`) and minimal VRAM (`590.58 MiB` P0 / `294.27 MiB` P1 in `vram_by_profile.csv`), BigGAN still records the lowest CLIP alignment in every category (`clip_by_model_category.csv`):
  - `portrait`: `0.0794` (worst overall; ImageNet lacks generic human portrait classes)
  - `architecture`: `0.1653`
  - `wildlife_landscape`: `0.1683` (sharp textures `2606.79` LapVar and highest color entropy `5.5956` bits in `quality_proxies_by_model_category.csv`, yet coarse ImageNet taxonomy trails prompt-matched diffusion)
  - `multi_object`: `0.1891` (cannot compose multiple requested objects, counts, or spatial relations)
  - `typography`: `0.1970` (produces sign textures with pseudo-glyphs rather than readable text)
- **Truncation trade-off (`truncation_diversity_fidelity.csv`):** Lowering truncation $\psi$ from `1.0` to `0.2` sharpens Laplacian variance (`1173.83` -> `1597.20`) at the cost of a **4.15x drop** in CLIP embedding diversity (`0.1109` -> `0.0267`), quantifying mode-collapse risk at tight truncation.

### 1.3 Stable Diffusion 1.5 (`sd15`) — Baseline Memory Ceiling, Typography & Attribute Binding
- **FP32 baseline exceeds practical WDDM ceiling:** Under `P0` (FP32, vanilla attention), SD 1.5 requires `8094.70 ms` median latency and `6261.65 MiB` PyTorch peak allocation (`latency_by_profile.csv`, `vram_by_profile.csv`), which pushed total NVML memory to `7698.62 MiB` in `vram_budget_measured.csv` — above the `7000 MiB` usable WDDM ceiling (`fits_ceiling=False`).
- **Optimization resolves memory/latency (`speedup_vs_p0.csv`):** Switching to `P2` (FP16 + TF32 + PyTorch SDPA + VAE slicing) delivers **`3.112x` speedup** (`2600.96 ms`, IQR `0.73 ms`) and cuts torch allocation by **`-3586.48 MiB`** (`2675.17 MiB`, -57.3%), comfortably fitting in 8 GB.
- **Residual semantic failures:** `typography` is SD 1.5's lowest CLIP category (`0.3079`) due to UNet sub-word/glyph confusion, and `multi_object` yields its lowest texture sharpness (`225.89` LapVar) and color entropy (`3.4961` bits), reflecting color bleed and merged/omitted objects on complex multi-attribute prompts. Increasing CFG (`cfg_sweep_metrics.csv`) reduces sharpness monotonically (`3127.88` at CFG=1.0 -> `682.54` at CFG=15.0).

### 1.4 SDXL-Turbo (`sdxl_turbo`) — Offload PCIe Overhead & Thermal Sensitivity
- **Cannot reside fully on 8 GB VRAM:** Without offload, `sdxl_turbo` under `P2` is marked `status=unsupported` (`latency_by_profile.csv`) because its footprint exceeds the 8 GB WDDM budget. Enabling `P3` (`enable_model_cpu_offload()` + `madebyollin/sdxl-vae-fp16-fix`) fits within `5083.22 MiB` torch allocation (`5270.0 MiB` NVML delta, `vram_by_profile.csv`).
- **Highest alignment, highest latency variance:** SDXL-Turbo achieves top CLIP alignment in 4 of 5 categories (`0.3730` typography, `0.3639` multi-object, `0.3547` portrait, `0.3173` architecture), but sequential CPU-GPU module transfers incur a `5990.81 ms` isolated median (IQR `425.79 ms`, `throttle_suspected=True`), rising to `27.6-40.6 s` during sustained 20-cell quality runs, while scoring softer in portrait sharpness (`221.26` LapVar) and locking users into 1-4 steps with `CFG=0.0`.

---

## 2. Concrete Improvement Recommendations

1. **Upgrade to DiT / Flow-Matching Backbones for Typography & Composition:** Models with large T5/CLIP multi-text encoders and joint text-image attention (e.g., SD 3 / FLUX.1) directly address SD 1.5's `0.3079` typography and multi-object attribute-binding gaps.
2. **Adopt 4-bit/8-bit Weight Quantization (`bitsandbytes` NF4 / `torchao` INT8):** Quantizing SDXL / DiT UNets eliminates the PCIe bottleneck seen in `sdxl_turbo` `P3` (`5990.8 ms` -> `40 s` under sustained offload), keeping weights permanently resident inside the 7,000 MiB WDDM envelope.
3. **Add Structural & Spatial Conditioning (`ControlNet`, Regional Attention / Layout-to-Image):** Use bounding-box cross-attention masks or depth/canny ControlNets to prevent color bleed (`multi_object`) and curved verticals (`architecture`) without raising CFG above `7.5`.
4. **Domain-Specific LoRA & Detailer Passes for Portraits:** Apply lightweight human-anatomy / hand-focused LoRAs (or localized face/hand inpainting refinement) rather than global CFG escalation, preserving natural skin texture (`laplacian_variance`) without over-smoothing.
5. **Higher-Resolution Two-Stage Pipelines (`SDXL Base + fp16-fix VAE`):** On GPUs with >= 12-16 GB VRAM (or quantized on 8 GB), replacing 2-step adversarial distillation with 20-30 step `dpmpp_2m` flow/diffusion restores high-frequency detail (`924.04` LapVar for `sd15` `dpmpp_2m` @ 20 steps vs `221.26` for `sdxl_turbo` portraits).
