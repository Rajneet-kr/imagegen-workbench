"""CSV exporters for benchmark tables and Tab 4 optimization lab results."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from imagegen.contracts import BenchmarkCell


def export_lab_csv(df: pd.DataFrame, out_path: Path) -> Path:
    """Write a Tab 4 DataFrame to CSV and return the path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def export_benchmark_csvs(
    cells: list[BenchmarkCell],
    output_dir: Path,
    *,
    vae_df: pd.DataFrame | None = None,
    ablations: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Path]:
    """Export all benchmark summary CSV tables into output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    latency_rows = [
        {
            "cell_id": c.cell_id,
            "model_id": c.model_id.value,
            "profile": c.profile.value,
            "resolution": c.resolution,
            "batch_size": c.batch_size,
            "steps": c.steps,
            "status": c.status,
            "degraded": c.degraded,
            "latency_median_ms": c.latency_median_ms,
            "latency_iqr_ms": c.latency_iqr_ms,
            "throttle_suspected": c.throttle_suspected,
        }
        for c in cells
        if c.latencies_ms or c.status in {"unsupported", "oom_failed", "error"}
    ]
    p_lat = output_dir / "latency_by_profile.csv"
    pd.DataFrame(latency_rows).to_csv(p_lat, index=False)
    written["latency_by_profile"] = p_lat

    vram_rows = [
        {
            "cell_id": c.cell_id,
            "model_id": c.model_id.value,
            "profile": c.profile.value,
            "resolution": c.resolution,
            "batch_size": c.batch_size,
            "status": c.status,
            "peak_torch_alloc_mib": c.peak_torch_alloc_mib,
            "peak_nvml_delta_mib": c.peak_nvml_delta_mib,
            "vram_delta_vs_p0_mib": c.vram_delta_vs_p0_mib,
        }
        for c in cells
        if c.peak_torch_alloc_mib is not None or c.status in {"unsupported", "oom_failed"}
    ]
    p_vram = output_dir / "vram_by_profile.csv"
    pd.DataFrame(vram_rows).to_csv(p_vram, index=False)
    written["vram_by_profile"] = p_vram

    speedup_rows = [
        {
            "model_id": c.model_id.value,
            "profile": c.profile.value,
            "status": c.status,
            "degraded": c.degraded,
            "latency_median_ms": c.latency_median_ms,
            "speedup_vs_p0": None if c.degraded else c.speedup_vs_p0,
            "excluded_from_speedup": c.degraded or c.status != "ok",
        }
        for c in cells
        if c.latencies_ms or c.status == "unsupported"
    ]
    p_spd = output_dir / "speedup_vs_p0.csv"
    pd.DataFrame(speedup_rows).to_csv(p_spd, index=False)
    written["speedup_vs_p0"] = p_spd

    grouped: dict[tuple[str, str], list[BenchmarkCell]] = defaultdict(list)
    for c in cells:
        if c.proxies:
            grouped[(c.model_id.value, c.category.value)].append(c)

    proxy_rows: list[dict[str, object]] = []
    clip_rows: list[dict[str, object]] = []
    for (mod, cat), grp in sorted(grouped.items()):
        sharp_vals = [c.proxies["sharpness_lapvar"] for c in grp if "sharpness_lapvar" in c.proxies]
        ent_vals = [c.proxies["color_entropy"] for c in grp if "color_entropy" in c.proxies]
        clip_vals = [c.proxies["clip_score"] for c in grp if "clip_score" in c.proxies]
        proxy_rows.append(
            {
                "model_id": mod,
                "category": cat,
                "n": len(grp),
                "sharpness_lapvar_mean": (
                    round(sum(sharp_vals) / len(sharp_vals), 3) if sharp_vals else None
                ),
                "color_entropy_mean": (
                    round(sum(ent_vals) / len(ent_vals), 4) if ent_vals else None
                ),
            }
        )
        clip_rows.append(
            {
                "model_id": mod,
                "category": cat,
                "n": len(clip_vals),
                "clip_score_mean": (
                    round(sum(clip_vals) / len(clip_vals), 4) if clip_vals else None
                ),
            }
        )

    p_prox = output_dir / "quality_proxies_by_model_category.csv"
    pd.DataFrame(proxy_rows).to_csv(p_prox, index=False)
    written["quality_proxies_by_model_category"] = p_prox

    p_clip = output_dir / "clip_by_model_category.csv"
    pd.DataFrame(clip_rows).to_csv(p_clip, index=False)
    written["clip_by_model_category"] = p_clip

    p_vae = output_dir / "vae_psnr_ssim_vs_sigma.csv"
    if vae_df is not None:
        vae_df.to_csv(p_vae, index=False)
    else:
        pd.DataFrame(columns=["sigma", "psnr_db", "ssim"]).to_csv(p_vae, index=False)
    written["vae_psnr_ssim_vs_sigma"] = p_vae

    if ablations:
        for name, df in ablations.items():
            p_ab = output_dir / f"{name}.csv"
            df.to_csv(p_ab, index=False)
            written[name] = p_ab

    return written
