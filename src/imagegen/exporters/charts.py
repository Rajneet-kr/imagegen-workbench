"""Publication-ready 200 dpi matplotlib charts and category contact sheets."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

from imagegen.contracts import BenchmarkCell

CHART_DPI = 200
PHYSICAL_VRAM_MIB = 8188.0
USABLE_CEILING_MIB = 7000.0
CONTACT_TILE_PX = 256
CONTACT_CAPTION_H = 28


def _ok_latency_cells(cells: list[BenchmarkCell]) -> list[BenchmarkCell]:
    return [c for c in cells if c.latency_median_ms is not None and c.status in {"ok", "degraded"}]


def build_latency_bar_figure(cells: list[BenchmarkCell]) -> Figure:
    """Build grouped latency bar chart with IQR error bars."""
    valid = _ok_latency_cells(cells)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=CHART_DPI)
    if not valid:
        ax.text(0.5, 0.5, "No latency measurements available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    labels = [f"{c.model_id.value}\n{c.profile.value}" for c in valid]
    medians = [float(c.latency_median_ms or 0.0) for c in valid]
    iqr_half = [float(c.latency_iqr_ms or 0.0) / 2.0 for c in valid]
    colors = ["#f59e0b" if c.degraded else "#2563eb" for c in valid]

    xs = np.arange(len(valid))
    ax.bar(xs, medians, yerr=iqr_half, capsize=4, color=colors, edgecolor="#1e293b", alpha=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("Latency by Model & Optimization Profile (error bars = IQR/2)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def build_vram_bar_figure(cells: list[BenchmarkCell]) -> Figure:
    """Build peak VRAM bar chart with 8,188 MiB physical & 7,000 MiB ceiling lines."""
    valid = [c for c in cells if c.peak_torch_alloc_mib is not None]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=CHART_DPI)
    if not valid:
        ax.text(0.5, 0.5, "No VRAM measurements available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    labels = [f"{c.model_id.value}\n{c.profile.value}" for c in valid]
    torch_peaks = [float(c.peak_torch_alloc_mib or 0.0) for c in valid]
    nvml_deltas = [float(c.peak_nvml_delta_mib or 0.0) for c in valid]

    xs = np.arange(len(valid))
    width = 0.36
    ax.bar(xs - width / 2, torch_peaks, width, label="Torch Alloc Peak (MiB)", color="#10b981")
    ax.bar(xs + width / 2, nvml_deltas, width, label="NVML Delta (MiB)", color="#6366f1")

    ax.axhline(
        PHYSICAL_VRAM_MIB,
        color="#dc2626",
        linestyle="--",
        linewidth=1.3,
        label="8 GB Physical (8,188 MiB)",
    )
    ax.axhline(
        USABLE_CEILING_MIB,
        color="#d97706",
        linestyle=":",
        linewidth=1.5,
        label="Usable WDDM Ceiling (7,000 MiB)",
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Memory (MiB)")
    ax.set_ylim(0, max(PHYSICAL_VRAM_MIB * 1.08, max(torch_peaks, default=0.0) * 1.12))
    ax.set_title("Peak VRAM by Model & Profile")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def build_speedup_bar_figure(cells: list[BenchmarkCell]) -> Figure:
    """Build speedup vs P0 bar chart (degraded cells excluded)."""
    valid = [
        c for c in cells if c.speedup_vs_p0 is not None and not c.degraded and c.status == "ok"
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=CHART_DPI)
    if not valid:
        ax.text(0.5, 0.5, "No non-degraded speedup vs P0 data", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    labels = [f"{c.model_id.value}\n{c.profile.value}" for c in valid]
    speedups = [float(c.speedup_vs_p0 or 0.0) for c in valid]
    xs = np.arange(len(valid))
    bars = ax.bar(xs, speedups, color="#0ea5e9", edgecolor="#0f172a")
    ax.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.0)
    for bar, spd in zip(bars, speedups, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.05,
            f"{spd:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Speedup vs P0 (x)")
    ax.set_title("Speedup vs P0 Baseline (Degraded Cells Excluded)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def _save_fig(fig: Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=CHART_DPI)
    plt.close(fig)
    return path


def save_model_category_heatmaps(cells: list[BenchmarkCell], output_dir: Path) -> list[Path]:
    """Generate Model x Category heatmaps for CLIP score and sharpness when available."""
    saved: list[Path] = []
    for metric_key, fname, title in (
        ("clip_score", "heatmap_clip.png", "Mean CLIP Score (Model x Category)"),
        ("sharpness_lapvar", "heatmap_sharpness.png", "Mean Sharpness (Laplacian Var)"),
    ):
        buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
        models_set: set[str] = set()
        cats_set: set[str] = set()
        for c in cells:
            if metric_key in c.proxies:
                buckets[(c.model_id.value, c.category.value)].append(c.proxies[metric_key])
                models_set.add(c.model_id.value)
                cats_set.add(c.category.value)
        if not buckets:
            continue
        models = sorted(models_set)
        cats = sorted(cats_set)
        mat = np.full((len(models), len(cats)), np.nan)
        for i, m in enumerate(models):
            for j, cat in enumerate(cats):
                vals = buckets.get((m, cat))
                if vals:
                    mat[i, j] = float(np.mean(vals))

        fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=CHART_DPI)
        im = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_xticks(np.arange(len(cats)))
        ax.set_xticklabels(cats, rotation=20, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(models, fontsize=8)
        for i in range(len(models)):
            for j in range(len(cats)):
                if not np.isnan(mat[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{mat[i, j]:.2f}",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8,
                    )
        fig.colorbar(im, ax=ax)
        ax.set_title(title)
        fig.tight_layout()
        saved.append(_save_fig(fig, Path(output_dir) / fname))
    return saved


def save_contact_sheets(cells: list[BenchmarkCell], output_dir: Path) -> list[Path]:
    """Build per-category contact sheets (rows=models, cols=seeds/prompts) with captions."""
    by_cat: dict[str, list[BenchmarkCell]] = defaultdict(list)
    for c in cells:
        if c.image_path and Path(c.image_path).is_file():
            by_cat[c.category.value].append(c)

    saved: list[Path] = []
    sheet_dir = Path(output_dir) / "contact_sheets"
    for cat, cat_cells in sorted(by_cat.items()):
        by_model: dict[str, list[BenchmarkCell]] = defaultdict(list)
        for c in cat_cells:
            by_model[c.model_id.value].append(c)

        models = sorted(by_model.keys())
        max_cols = max(len(v) for v in by_model.values())
        canvas_w = max_cols * CONTACT_TILE_PX
        canvas_h = len(models) * (CONTACT_TILE_PX + CONTACT_CAPTION_H)
        canvas = Image.new("RGB", (canvas_w, canvas_h), color=(248, 250, 252))
        draw = ImageDraw.Draw(canvas)

        for row_idx, mod in enumerate(models):
            row_cells = sorted(by_model[mod], key=lambda c: (c.prompt_id, c.seed))
            for col_idx, cell in enumerate(row_cells):
                x0 = col_idx * CONTACT_TILE_PX
                y0 = row_idx * (CONTACT_TILE_PX + CONTACT_CAPTION_H)
                if cell.image_path:
                    with Image.open(cell.image_path) as im:
                        tile = im.convert("RGB").resize(
                            (CONTACT_TILE_PX, CONTACT_TILE_PX), Image.Resampling.BILINEAR
                        )
                    canvas.paste(tile, (x0, y0))
                caption = f"{mod} | {cell.prompt_id} | s={cell.seed}"
                draw.text((x0 + 6, y0 + CONTACT_TILE_PX + 6), caption, fill=(15, 23, 42))

        sheet_dir.mkdir(parents=True, exist_ok=True)
        out_path = sheet_dir / f"{cat}.png"
        canvas.save(out_path, format="PNG")
        saved.append(out_path)
    return saved


def export_benchmark_charts(cells: list[BenchmarkCell], output_dir: Path) -> dict[str, Path]:
    """Save all benchmark PNG charts and contact sheets into output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    written["latency_by_profile"] = _save_fig(
        build_latency_bar_figure(cells), output_dir / "latency_by_profile.png"
    )
    written["vram_by_profile"] = _save_fig(
        build_vram_bar_figure(cells), output_dir / "vram_by_profile.png"
    )
    written["speedup_vs_p0"] = _save_fig(
        build_speedup_bar_figure(cells), output_dir / "speedup_vs_p0.png"
    )
    for idx, hm_path in enumerate(save_model_category_heatmaps(cells, output_dir)):
        written[f"heatmap_{idx}"] = hm_path
    for sheet_path in save_contact_sheets(cells, output_dir):
        written[f"contact_sheet_{sheet_path.stem}"] = sheet_path
    return written
