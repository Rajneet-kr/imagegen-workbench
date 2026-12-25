"""Report bundle exporter: Markdown report, CSV tables, charts, manifest, and zip."""

from __future__ import annotations

import csv
import shutil
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from imagegen.contracts import (
    BenchmarkCell,
    GenerationResult,
    ReportBundleManifest,
    TelemetrySnapshot,
)
from imagegen.exporters.charts import (
    export_benchmark_charts,
    save_contact_sheets,
)

CHART_DPI = 200


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return path


def _export_runs_csv(path: Path, runs: list[GenerationResult]) -> Path:
    cols = [
        "run_id",
        "created_at",
        "status",
        "model_id",
        "category",
        "profile",
        "seed",
        "steps",
        "cfg",
        "scheduler",
        "truncation",
        "width",
        "height",
        "prompt_hash",
        "degradations",
        "image_paths",
    ]
    rows = [
        {
            "run_id": r.run_id,
            "created_at": r.created_at.isoformat(),
            "status": r.status,
            "model_id": r.request.model_id.value,
            "category": r.request.category.value,
            "profile": r.request.profile.value,
            "seed": r.request.seed,
            "steps": r.request.steps,
            "cfg": r.request.cfg,
            "scheduler": r.request.scheduler.value,
            "truncation": r.request.truncation,
            "width": r.request.width,
            "height": r.request.height,
            "prompt_hash": r.request.prompt_hash(),
            "degradations": ";".join(r.degradations),
            "image_paths": ";".join(r.image_paths),
        }
        for r in runs
    ]
    return _write_csv(path, cols, rows)


def _export_telemetry_csv(
    path: Path,
    telemetry_by_run: dict[str, list[TelemetrySnapshot]],
) -> Path:
    cols = [
        "run_id",
        "stage",
        "latency_ms",
        "wall_ms",
        "it_per_s",
        "torch_alloc_peak_mib",
        "torch_reserved_peak_mib",
        "nvml_used_peak_mib",
        "nvml_vram_delta_mib",
        "gpu_util_mean_pct",
        "sm_clock_mhz_mean",
        "temp_c_max",
        "power_w_mean",
        "throttle_suspected",
    ]
    rows: list[dict[str, Any]] = []
    for run_id, snaps in telemetry_by_run.items():
        for snap in snaps:
            rows.append(
                {
                    "run_id": run_id,
                    "stage": snap.stage,
                    "latency_ms": snap.latency_ms,
                    "wall_ms": snap.wall_ms,
                    "it_per_s": snap.it_per_s,
                    "torch_alloc_peak_mib": snap.torch_alloc_peak_mib,
                    "torch_reserved_peak_mib": snap.torch_reserved_peak_mib,
                    "nvml_used_peak_mib": snap.nvml_used_peak_mib,
                    "nvml_vram_delta_mib": snap.nvml_vram_delta_mib,
                    "gpu_util_mean_pct": snap.gpu_util_mean_pct,
                    "sm_clock_mhz_mean": snap.sm_clock_mhz_mean,
                    "temp_c_max": snap.temp_c_max,
                    "power_w_mean": snap.power_w_mean,
                    "throttle_suspected": int(snap.throttle_suspected),
                }
            )
    return _write_csv(path, cols, rows)


def _export_defects_csv(path: Path, audits: list[dict[str, Any]]) -> Path:
    cols = [
        "audit_id",
        "run_id",
        "image_id",
        "category",
        "model_id",
        "severity",
        "confirmed_codes",
        "suggested_codes",
        "notes",
        "created_at",
    ]
    rows = [
        {
            "audit_id": a.get("audit_id", ""),
            "run_id": a.get("run_id", ""),
            "image_id": a.get("image_id", ""),
            "category": a.get("category", ""),
            "model_id": a.get("model_id", ""),
            "severity": a.get("severity", 0),
            "confirmed_codes": ";".join(a.get("confirmed_codes", [])),
            "suggested_codes": ";".join(a.get("suggested_codes", [])),
            "notes": a.get("notes", ""),
            "created_at": a.get("created_at", ""),
        }
        for a in audits
    ]
    return _write_csv(path, cols, rows)


def _export_benchmark_cells_csv(path: Path, cells: list[BenchmarkCell]) -> Path:
    cols = [
        "cell_id",
        "benchmark_id",
        "model_id",
        "profile",
        "category",
        "status",
        "degraded",
        "throttle_suspected",
        "latency_median_ms",
        "latency_iqr_ms",
        "peak_torch_alloc_mib",
        "peak_nvml_delta_mib",
        "speedup_vs_p0",
        "vram_delta_vs_p0_mib",
        "clip_score_mean",
        "sharpness_mean",
        "color_entropy_mean",
    ]
    rows = [
        {
            "cell_id": c.cell_id,
            "benchmark_id": c.benchmark_id,
            "model_id": c.model_id.value,
            "profile": c.profile.value,
            "category": c.category.value,
            "status": c.status,
            "degraded": int(c.degraded),
            "throttle_suspected": int(c.throttle_suspected),
            "latency_median_ms": c.latency_median_ms,
            "latency_iqr_ms": c.latency_iqr_ms,
            "peak_torch_alloc_mib": c.peak_torch_alloc_mib,
            "peak_nvml_delta_mib": c.peak_nvml_delta_mib,
            "speedup_vs_p0": c.speedup_vs_p0,
            "vram_delta_vs_p0_mib": c.vram_delta_vs_p0_mib,
            "clip_score_mean": c.proxies.get("clip_score", ""),
            "sharpness_mean": c.proxies.get("sharpness_lapvar", ""),
            "color_entropy_mean": c.proxies.get("color_entropy", ""),
        }
        for c in cells
    ]
    return _write_csv(path, cols, rows)


def _save_defect_summary_chart(path: Path, audits: list[dict[str, Any]]) -> Path | None:
    counts: Counter[str] = Counter()
    for audit in audits:
        for code in audit.get("confirmed_codes", []):
            counts[str(code)] += 1
    if not counts:
        return None
    fig, ax = plt.subplots(figsize=(7, 4), dpi=CHART_DPI)
    labels, values = zip(*counts.most_common(12), strict=True)
    ax.barh(list(labels)[::-1], list(values)[::-1], color="#2563eb")
    ax.set_xlabel("Confirmed Defect Count")
    ax.set_title("Confirmed Defects Across Audited Runs")
    fig.tight_layout()
    fig.savefig(path, dpi=CHART_DPI)
    plt.close(fig)
    return path


def _save_run_contact_sheets(bundle_dir: Path, runs: list[GenerationResult]) -> None:
    run_cells: list[BenchmarkCell] = []
    for run in runs:
        if not run.image_paths or not Path(run.image_paths[0]).is_file():
            continue
        run_cells.append(
            BenchmarkCell(
                cell_id=f"run_{run.run_id}",
                benchmark_id="runs",
                category=run.request.category,
                model_id=run.request.model_id,
                profile=run.request.profile,
                prompt_id=run.run_id[:12],
                seed=run.request.seed,
                steps=run.request.steps,
                cfg=run.request.cfg,
                resolution=run.request.width,
                batch_size=run.request.num_images,
                status="ok",
                latencies_ms=[],
                latency_median_ms=None,
                latency_iqr_ms=None,
                peak_torch_alloc_mib=None,
                peak_nvml_delta_mib=None,
                speedup_vs_p0=None,
                vram_delta_vs_p0_mib=None,
                proxies=dict(run.proxies),
                image_path=run.image_paths[0],
                throttle_suspected=False,
                degraded=False,
            )
        )
    if run_cells:
        save_contact_sheets(run_cells, bundle_dir)


def _build_report_markdown(  # noqa: PLR0913
    *,
    bundle_id: str,
    created_at: datetime,
    runs: list[GenerationResult],
    audits: list[dict[str, Any]],
    benchmark_cells: list[BenchmarkCell],
    limitations_text: str,
    benchmark_id: str | None,
    env_info: dict[str, Any] | None,
) -> str:
    models_seen = sorted({r.request.model_id.value for r in runs})
    categories_seen = sorted({r.request.category.value for r in runs})
    lat_cells = [c for c in benchmark_cells if c.status == "ok" and c.latency_median_ms is not None]
    vae_cells = [c for c in benchmark_cells if c.status == "ok" and "psnr" in c.proxies]
    env_summary = (
        ", ".join(f"{k}={v}" for k, v in sorted(env_info.items()))
        if env_info
        else "Local workstation configuration recorded in SQLite / configs/settings.yaml."
    )

    lines = [
        f"# ImageGen Workbench Report Bundle ({bundle_id})",
        "",
        f"Generated: {created_at.isoformat()}",
        "",
        "## Objective",
        "Evaluate generative image synthesis architectures (VAE, BigGAN, SD 1.5, SDXL-Turbo) "
        "on an 8 GB RTX 4060 Laptop GPU, quantifying precision/SDPA/offload trade-offs, "
        "latent-space geometry, and empirical failure modes.",
        "",
        "## Setup",
        f"- Environment: {env_summary}",
        f"- Recorded runs: {len(runs)}",
        f"- Recorded defect audits: {len(audits)}",
        f"- Benchmark cells included: {len(benchmark_cells)} "
        f"(benchmark_id={benchmark_id or 'none'})",
        "",
        "## Models",
        "- Covered models in exported runs: "
        + (", ".join(models_seen) if models_seen else "none recorded yet"),
        "- Covered categories: "
        + (", ".join(categories_seen) if categories_seen else "none recorded yet"),
        "",
        "## Optimization Results",
    ]
    if lat_cells:
        lines.append(
            f"- Measured {len(lat_cells)} latency benchmark cell(s); see `benchmark_cells.csv` "
            "and exported `latency_by_profile.png` / `vram_by_profile.png` / `speedup_vs_p0.png`."
        )
    else:
        lines.append("- No completed latency benchmark cells were found in this database snapshot.")

    lines.extend(["", "## Latent-Space Findings"])
    if vae_cells:
        lines.append(
            f"- Recorded {len(vae_cells)} VAE sweep benchmark cell(s) measuring PSNR/SSIM "
            "degradation under Gaussian latent perturbation."
        )
    else:
        lines.append(
            "- Interactive VAE, BigGAN truncation/SLERP, and diffusion x_T SLERP checks are "
            "available via Tab 3 and recorded when VAE benchmark passes run."
        )

    lines.extend(
        [
            "",
            "## Defect Analysis",
            f"- Total audit records: {len(audits)} (see `defects.csv` for full per-run tags).",
            "",
            "## Limitations",
            limitations_text,
            "",
            "## Improvements",
            "- Apply FP16 + SDPA (`P2`) on SD 1.5 for lower VRAM and latency without quality "
            "regression, and `P3` (CPU offload + fp16-fix VAE) to run SDXL-Turbo within the "
            "7,000 MiB WDDM usable ceiling.",
            "",
            "## Reproducibility",
            "- Deterministic seeds, prompt hashes, optimization profiles, and embedded PNG `tEXt` "
            "`imagegen.request` metadata are persisted in `runs.csv`, `telemetry.csv`, and "
            "`manifest.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def export_report_bundle(  # noqa: PLR0913
    *,
    runs: list[GenerationResult],
    telemetry_by_run: dict[str, list[TelemetrySnapshot]],
    audits_with_tags: list[dict[str, Any]],
    benchmark_cells: list[BenchmarkCell],
    limitations_text: str,
    output_root: Path,
    benchmark_id: str | None = None,
    env_info: dict[str, Any] | None = None,
    existing_charts_dir: Path | None = None,
) -> ReportBundleManifest:
    """Create a complete timestamped report bundle directory, manifest.json, and zip archive."""
    now = datetime.now(UTC)
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")
    bundle_id = f"bundle_{stamp}"
    bundle_dir = output_root / bundle_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    _export_runs_csv(bundle_dir / "runs.csv", runs)
    _export_telemetry_csv(bundle_dir / "telemetry.csv", telemetry_by_run)
    _export_defects_csv(bundle_dir / "defects.csv", audits_with_tags)
    _export_benchmark_cells_csv(bundle_dir / "benchmark_cells.csv", benchmark_cells)

    (bundle_dir / "limitations.md").write_text(
        f"# Empirical Limitations Summary\n\n{limitations_text}\n",
        encoding="utf-8",
    )
    report_md = _build_report_markdown(
        bundle_id=bundle_id,
        created_at=now,
        runs=runs,
        audits=audits_with_tags,
        benchmark_cells=benchmark_cells,
        limitations_text=limitations_text,
        benchmark_id=benchmark_id,
        env_info=env_info,
    )
    (bundle_dir / "report.md").write_text(report_md, encoding="utf-8")

    if benchmark_cells:
        export_benchmark_charts(benchmark_cells, bundle_dir)

    _save_defect_summary_chart(bundle_dir / "defects_by_code.png", audits_with_tags)
    _save_run_contact_sheets(bundle_dir, runs)

    if existing_charts_dir is not None and existing_charts_dir.is_dir():
        for src_png in existing_charts_dir.glob("*.png"):
            dst = bundle_dir / src_png.name
            if not dst.exists():
                shutil.copy2(src_png, dst)

    rel_files = sorted(
        p.relative_to(bundle_dir).as_posix() for p in bundle_dir.rglob("*") if p.is_file()
    )
    rel_files.append("manifest.json")
    rel_files = sorted(set(rel_files))

    zip_path = output_root / f"{bundle_id}.zip"
    manifest = ReportBundleManifest(
        bundle_id=bundle_id,
        created_at=now,
        output_dir=str(bundle_dir),
        zip_path=str(zip_path),
        files=rel_files,
        run_count=len(runs),
        audit_count=len(audits_with_tags),
        benchmark_id=benchmark_id,
    )
    (bundle_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rel_files:
            zf.write(bundle_dir / rel, arcname=rel)

    return manifest
