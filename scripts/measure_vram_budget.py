"""Measure actual RTX 4060 VRAM budget and latency per model/profile -> CSV."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

from imagegen.contracts import Category, GenerationRequest, ModelId, ProfileId, SchedulerId
from imagegen.manager import ModelManager, build_default_loaders, build_vram_estimates
from imagegen.optimization import precision_scope
from imagegen.settings import load_models_registry, load_profiles, load_settings
from imagegen.telemetry import TelemetryCollector

OUTPUT_CSV = Path("docs/results/vram_budget_measured.csv")
PROMPT = "wide-angle photo of a symmetrical modern atrium with straight marble columns"


def main() -> int:
    """Run all Milestone 2 model/profile combinations and write vram_budget_measured.csv."""
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available.")
        return 1

    settings = load_settings(Path("configs/settings.yaml"))
    registry = load_models_registry(Path("configs/models.yaml"))
    profiles = load_profiles(Path("configs/profiles.yaml"))
    ceiling_mib = settings.vram.ceiling_mib

    loaders = build_default_loaders(settings, registry, profiles)
    mgr = ModelManager(
        loaders=loaders,
        vram_estimates=build_vram_estimates(registry),
        safety_margin_mib=settings.vram.safety_margin_mib,
        leak_tolerance_mib=settings.vram.leak_tolerance_mib,
    )

    cells: list[tuple[ModelId, ProfileId, int, int]] = [
        (ModelId.BIGGAN_DEEP_256, ProfileId.P0, 256, 1),
        (ModelId.BIGGAN_DEEP_256, ProfileId.P1, 256, 1),
        (ModelId.VAE_SD15, ProfileId.P0, 512, 1),
        (ModelId.VAE_SD15, ProfileId.P2, 512, 1),
        (ModelId.SD15, ProfileId.P0, 512, 25),
        (ModelId.SD15, ProfileId.P1B, 512, 25),
        (ModelId.SD15, ProfileId.P1, 512, 25),
        (ModelId.SD15, ProfileId.P2, 512, 25),
        (ModelId.SD15, ProfileId.P3, 512, 25),
        (ModelId.SDXL_TURBO, ProfileId.P3, 512, 2),
    ]

    rows: list[dict[str, object]] = []
    for model_id, profile_id, res_px, steps in cells:
        print(
            f"Measuring {model_id.value} / {profile_id.value} ({res_px}x{res_px}, {steps} steps)..."
        )
        req = GenerationRequest(
            request_id=f"vram-{model_id.value}-{profile_id.value}",
            category=Category.ARCHITECTURE,
            model_id=model_id,
            profile=profile_id,
            prompt=PROMPT,
            imagenet_class="palace",
            seed=42,
            steps=steps,
            cfg=0.0 if model_id == ModelId.SDXL_TURBO else 7.5,
            scheduler=SchedulerId.DPMPP_2M,
            width=res_px,
            height=res_px,
        )
        try:
            with mgr.lease(model_id, profile_id) as engine:
                # 1 warm-up step/pass excluded from measurement
                _ = engine.generate(req.model_copy(update={"steps": 1}))
                with (
                    precision_scope(profile_id),
                    TelemetryCollector(stage="generate", num_steps=steps) as tc,
                ):
                    res = engine.generate(req)
                snap = tc.snapshot
                if snap is None:
                    raise RuntimeError("TelemetrySnapshot missing")
                fits = snap.nvml_used_peak_mib <= ceiling_mib
                rows.append(
                    {
                        "model": model_id.value,
                        "profile": profile_id.value,
                        "resolution": res_px,
                        "steps": steps,
                        "status": res.status,
                        "torch_alloc_peak_mib": round(snap.torch_alloc_peak_mib, 2),
                        "torch_reserved_peak_mib": round(snap.torch_reserved_peak_mib, 2),
                        "nvml_used_peak_mib": round(snap.nvml_used_peak_mib, 2),
                        "nvml_vram_delta_mib": round(snap.nvml_vram_delta_mib, 2),
                        "latency_ms": round(snap.latency_ms or snap.wall_ms, 2),
                        "fits_ceiling": fits,
                    }
                )
        except Exception as exc:
            rows.append(
                {
                    "model": model_id.value,
                    "profile": profile_id.value,
                    "resolution": res_px,
                    "steps": steps,
                    "status": f"error:{type(exc).__name__}",
                    "torch_alloc_peak_mib": 0.0,
                    "torch_reserved_peak_mib": 0.0,
                    "nvml_used_peak_mib": 0.0,
                    "nvml_vram_delta_mib": 0.0,
                    "latency_ms": 0.0,
                    "fits_ceiling": False,
                }
            )
        finally:
            mgr.evict()

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "profile",
        "resolution",
        "steps",
        "status",
        "torch_alloc_peak_mib",
        "torch_reserved_peak_mib",
        "nvml_used_peak_mib",
        "nvml_vram_delta_mib",
        "latency_ms",
        "fits_ceiling",
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {OUTPUT_CSV}:")
    print(OUTPUT_CSV.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
