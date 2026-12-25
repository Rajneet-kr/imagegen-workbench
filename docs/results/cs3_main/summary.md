# Benchmark Summary: `cs3_main`

Total cells recorded: **68** (unsupported: 1, degraded: 0)

## Latency & VRAM by Profile

| model | profile | status | median_ms | iqr_ms | torch_alloc_mib | nvml_delta_mib | speedup_vs_p0 | throttle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| biggan_deep_256 | P0 | ok | 42.706 | 1.413 | 590.58 | 2.0 | 1.0 | False |
| biggan_deep_256 | P1 | ok | 39.185 | 0.889 | 294.27 | 2.0 | 1.09 | False |
| sd15 | P0 | ok | 8094.697 | 12.405 | 6261.65 | 0.0 | 1.0 | False |
| sd15 | P1 | ok | 3582.472 | 6.321 | 3145.11 | 0.0 | 2.26 | False |
| sd15 | P1b | ok | 6534.485 | 450.026 | 6261.65 | 0.0 | 1.239 | True |
| sd15 | P2 | ok | 2600.96 | 0.725 | 2675.17 | 0.0 | 3.112 | False |
| sdxl_turbo | P3 | ok | 5990.812 | 425.789 | 5083.22 | 5270.0 |  | True |
| sdxl_turbo | P2 | unsupported |  |  |  |  |  | False |
| biggan_deep_256 | P1 | ok | 355.182 | 0.0 | 293.27 | 212.0 |  | False |
| biggan_deep_256 | P1 | ok | 123.495 | 0.0 | 870.84 | 72.0 |  | False |
| biggan_deep_256 | P1 | ok | 68.261 | 0.0 | 871.59 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 88.621 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 70.099 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 60.454 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 84.617 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 78.265 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 71.454 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 49.689 | 0.0 | 871.59 | 2.0 |  | False |
| biggan_deep_256 | P1 | ok | 53.922 | 0.0 | 872.34 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 50.372 | 0.0 | 872.34 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 42.684 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 47.178 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 68.723 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 77.289 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 51.706 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 60.668 | 0.0 | 873.22 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 54.446 | 0.0 | 871.59 | 0.0 |  | False |
| biggan_deep_256 | P1 | ok | 80.853 | 0.0 | 872.34 | 0.0 |  | False |
| sd15 | P2 | ok | 2945.442 | 0.0 | 3268.5 | 1126.0 |  | False |
| sd15 | P2 | ok | 2619.508 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2606.172 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2612.977 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2605.217 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2607.097 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2620.752 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2605.251 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2612.798 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2632.135 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2618.102 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2610.771 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2620.829 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2610.136 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2606.164 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2610.654 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2607.218 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2615.32 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2603.158 | 0.0 | 3268.5 | 0.0 |  | False |
| sd15 | P2 | ok | 2609.455 | 0.0 | 3268.5 | 0.0 |  | False |
| sdxl_turbo | P3 | ok | 15049.862 | 0.0 | 5662.44 | 5252.0 |  | False |
| sdxl_turbo | P3 | ok | 8344.135 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 5431.706 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 5393.957 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 6307.583 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 5172.578 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 5353.965 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 5481.719 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 4910.743 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 4497.888 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 5824.031 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 27596.695 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 36987.887 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 38961.379 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 35983.086 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 36598.301 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 39524.688 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 38404.57 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 40606.242 | 0.0 | 5662.44 | 5228.0 |  | False |
| sdxl_turbo | P3 | ok | 38516.156 | 0.0 | 5662.44 | 5228.0 |  | False |

## Claims Supported by Data

- **Peak non-degraded speedup:** `sd15` `P2` achieved `3.11x` over `P0` (`2601.0 ms`, see `speedup_vs_p0.csv`).
- **Support matrix enforced:** `1` unsupported cell(s) recorded explicitly as `status=unsupported` (see `latency_by_profile.csv`).

## Generated Artifacts

- `cfg_sweep_metrics`: `cfg_sweep_metrics.csv`
- `clip_by_model_category`: `clip_by_model_category.csv`
- `latency_by_profile`: `latency_by_profile.csv`
- `quality_proxies_by_model_category`: `quality_proxies_by_model_category.csv`
- `scheduler_comparison`: `scheduler_comparison.csv`
- `speedup_vs_p0`: `speedup_vs_p0.csv`
- `step_sweep_turbo`: `step_sweep_turbo.csv`
- `truncation_diversity_fidelity`: `truncation_diversity_fidelity.csv`
- `vae_psnr_ssim_vs_sigma`: `vae_psnr_ssim_vs_sigma.csv`
- `vram_by_profile`: `vram_by_profile.csv`
