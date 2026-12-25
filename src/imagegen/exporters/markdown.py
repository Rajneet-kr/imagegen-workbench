"""Markdown table and summary.md exporters for Tab 4 and CLI benchmarks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from imagegen.contracts import BenchmarkCell


def format_markdown_table(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    if df.empty:
        return "_No rows._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = [str(row[c]) if pd.notna(row[c]) else "" for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def export_lab_markdown(
    df: pd.DataFrame,
    model_id: str,
    out_path: Path | None = None,
) -> tuple[str, Path | None]:
    """Generate a Markdown table snippet for Tab 4 and optionally write it to disk."""
    md = f"### NVIDIA Optimization Lab — `{model_id}`\n\n{format_markdown_table(df)}\n"
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    return md, out_path


def generate_summary_markdown(
    benchmark_id: str,
    cells: list[BenchmarkCell],
    output_dir: Path,
    *,
    csv_paths: dict[str, Path] | None = None,
) -> Path:
    """Write summary.md with measured tables and a 'Claims Supported by Data' section."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lat_rows = [
        {
            "model": c.model_id.value,
            "profile": c.profile.value,
            "status": c.status,
            "median_ms": c.latency_median_ms,
            "iqr_ms": c.latency_iqr_ms,
            "torch_alloc_mib": c.peak_torch_alloc_mib,
            "nvml_delta_mib": c.peak_nvml_delta_mib,
            "speedup_vs_p0": None if c.degraded else c.speedup_vs_p0,
            "throttle": c.throttle_suspected,
        }
        for c in cells
        if c.latencies_ms or c.status in {"unsupported", "oom_failed", "error"}
    ]
    lat_df = pd.DataFrame(lat_rows)

    unsupported = [c for c in cells if c.status == "unsupported"]
    degraded = [c for c in cells if c.degraded]

    claims: list[str] = []
    ok_speedups = [c for c in cells if c.speedup_vs_p0 is not None and not c.degraded]
    if ok_speedups:
        best = max(ok_speedups, key=lambda c: float(c.speedup_vs_p0 or 0.0))
        claims.append(
            f"- **Peak non-degraded speedup:** `{best.model_id.value}` `{best.profile.value}` "
            f"achieved `{best.speedup_vs_p0:.2f}x` over `P0` (`{best.latency_median_ms:.1f} ms`, "
            "see `speedup_vs_p0.csv`)."
        )
    if unsupported:
        claims.append(
            f"- **Support matrix enforced:** `{len(unsupported)}` unsupported cell(s) recorded "
            "explicitly as `status=unsupported` (see `latency_by_profile.csv`)."
        )
    if degraded:
        claims.append(
            f"- **OOM degradation tracking:** `{len(degraded)}` degraded cell(s) excluded from "
            "speedup comparisons (`excluded_from_speedup=True` in `speedup_vs_p0.csv`)."
        )
    if not claims:
        claims.append(
            "- Benchmark cells persisted in `latency_by_profile.csv` and `vram_by_profile.csv`."
        )

    files_list = "\n".join(f"- `{k}`: `{p.name}`" for k, p in sorted((csv_paths or {}).items()))

    body = (
        f"# Benchmark Summary: `{benchmark_id}`\n\n"
        f"Total cells recorded: **{len(cells)}** "
        f"(unsupported: {len(unsupported)}, degraded: {len(degraded)})\n\n"
        "## Latency & VRAM by Profile\n\n"
        f"{format_markdown_table(lat_df)}\n\n"
        "## Claims Supported by Data\n\n"
        + "\n".join(claims)
        + "\n\n## Generated Artifacts\n\n"
        + (files_list or "_No CSV artifacts recorded._")
        + "\n"
    )
    out_path = output_dir / "summary.md"
    out_path.write_text(body, encoding="utf-8")
    return out_path
