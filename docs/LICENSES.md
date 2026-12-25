# Model & Software Licenses (`imagegen-workbench`)

This document records the license terms and research/educational usage constraints for all pretrained models integrated into `imagegen-workbench`.

## 1. Pretrained Models

| Model ID (Local) | Upstream Repository / Source | Architecture Role | License | Commercial Use | Usage Notes |
| --- | --- | --- | --- | --- | --- |
| `sd15` / `vae_sd15` | `stable-diffusion-v1-5/stable-diffusion-v1-5` (and `subfolder="vae"`) | Latent Diffusion + KL-VAE | CreativeML OpenRAIL-M | Subject to OpenRAIL-M Use Restrictions | Safety checker is disabled (`safety_checker=None`) solely for unfiltered academic defect analysis and VRAM parity; outputs are restricted to research/educational evaluation. |
| `sdxl_turbo` | `stabilityai/sdxl-turbo` | Distilled Adversarial Diffusion (1-4 steps, CFG=0.0) | Stability AI Non-Commercial Research Community License | **Prohibited** without separate commercial license | Strictly limited to non-commercial research, benchmarking, and educational coursework. |
| `vae_sdxl_fix` | `madebyollin/sdxl-vae-fp16-fix` | FP16-stable SDXL VAE override | CreativeML OpenRAIL++ (derived from SDXL VAE weights) | Subject to upstream OpenRAIL++ / Stability AI terms | Used in `P3` with `sdxl_turbo` to avoid FP16 overflow / `NaN` activations during decode without sacrificing FP16 memory savings. |
| `biggan_deep_256` | `biggan-deep-256` (`pytorch-pretrained-biggan` / DeepMind BigGAN TFHub) | Class-conditional GAN (256x256, 1,000 ImageNet classes) | Apache-2.0 (`pytorch-pretrained-biggan` and BigGAN weights) | Permitted under Apache-2.0 | Uses static ImageNet class indices in `configs/models.yaml` (`nltk` is not installed or required). |
| `clip` (auxiliary) | `openai/clip-vit-base-patch32` | Zero-shot text-image cosine alignment, diversity, and smoothness scoring | MIT License | Permitted under MIT | Auxiliary evaluation model with NVML headroom-aware GPU/CPU fallback policy (`>= 1024 MiB` free VRAM). |

## 2. Safety & Research Disclaimer

- This workbench disables the default SD 1.5 NSFW safety checker (`safety_checker=None`, `requires_safety_checker=False`) exclusively so that VRAM footprints remain strictly comparable across optimization profiles (`P0`-`P3`) and generated outputs are not silently zeroed out into false-positive black frames during defect inspection.
- All benchmark prompts (`configs/categories.yaml`) focus exclusively on benign portraits, architecture, signage typography, geometric objects, and wildlife landscapes for university coursework and empirical benchmarking.
