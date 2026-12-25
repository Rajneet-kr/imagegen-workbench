"""Pure VAE latent inspection, channel visualization, histogram, and diff heatmap ops."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from PIL import Image

UINT8_MAX = 255.0
CHANNEL_TILE_SIZE = 192
NORMAL_PDF_X_RANGE = 4.0
DEFAULT_DPI = 130
LATENT_NDIM = 4
MAX_GRID_CHANNELS = 4
RATIO_INT_TOL = 1e-3
MIN_RANGE_EPS = 1e-8


@dataclass(frozen=True)
class LatentFacts:
    """Compression ratio and distributional statistics of a VAE latent tensor."""

    latent_shape: tuple[int, ...]
    pixel_shape: tuple[int, ...]
    latent_values: int
    pixel_values: int
    compression_ratio: float
    ratio_label: str
    mean: float
    std: float
    min_val: float
    max_val: float


def compute_latent_facts(latents: torch.Tensor, image_size: tuple[int, int]) -> LatentFacts:
    """Compute latent vs pixel value counts and compression ratio (e.g. 48:1)."""
    width, height = image_size
    pixel_shape = (3, height, width)
    pixel_values = 3 * height * width

    if latents.ndim == LATENT_NDIM and latents.shape[0] == 1:
        l_shape = tuple(int(d) for d in latents.shape[1:])
    else:
        l_shape = tuple(int(d) for d in latents.shape)
    latent_values = int(np.prod(l_shape))
    ratio = pixel_values / max(1, latent_values)
    ratio_label = (
        f"{round(ratio)}:1" if abs(ratio - round(ratio)) < RATIO_INT_TOL else f"{ratio:.1f}:1"
    )

    flat = latents.detach().float().cpu()
    return LatentFacts(
        latent_shape=l_shape,
        pixel_shape=pixel_shape,
        latent_values=latent_values,
        pixel_values=pixel_values,
        compression_ratio=round(ratio, 2),
        ratio_label=ratio_label,
        mean=round(float(flat.mean()), 4),
        std=round(float(flat.std()), 4),
        min_val=round(float(flat.min()), 4),
        max_val=round(float(flat.max()), 4),
    )


def render_latent_channel_grid(
    latents: torch.Tensor,
    *,
    tile_size: int = CHANNEL_TILE_SIZE,
) -> Image.Image:
    """Render the 4 latent channels normalized per-channel as a 2x2 grayscale grid."""
    t = latents.detach().float().cpu()
    if t.ndim == LATENT_NDIM:
        t = t[0]
    channels = min(MAX_GRID_CHANNELS, t.shape[0])
    tiles: list[Image.Image] = []
    for idx in range(channels):
        ch = t[idx].numpy()
        c_min = float(ch.min())
        c_max = float(ch.max())
        denom = (c_max - c_min) if (c_max - c_min) > MIN_RANGE_EPS else 1.0
        norm = np.clip(((ch - c_min) / denom) * UINT8_MAX, 0.0, UINT8_MAX).astype(np.uint8)
        tile = Image.fromarray(norm, mode="L").convert("RGB")
        tiles.append(tile.resize((tile_size, tile_size), Image.Resampling.NEAREST))

    while len(tiles) < MAX_GRID_CHANNELS:
        tiles.append(Image.new("RGB", (tile_size, tile_size), color=(0, 0, 0)))

    canvas = Image.new("RGB", (tile_size * 2, tile_size * 2))
    canvas.paste(tiles[0], (0, 0))
    canvas.paste(tiles[1], (tile_size, 0))
    canvas.paste(tiles[2], (0, tile_size))
    canvas.paste(tiles[3], (tile_size, tile_size))
    return canvas


def render_difference_heatmap(orig: Image.Image, recon: Image.Image) -> Image.Image:
    """Compute pixel-wise absolute RGB difference and render as an inferno heatmap."""
    a = np.asarray(orig.convert("RGB"), dtype=np.float32)
    b = np.asarray(recon.convert("RGB").resize(orig.size), dtype=np.float32)
    diff = np.abs(a - b).mean(axis=2) / UINT8_MAX
    # Enhance subtle differences while keeping scale bounded [0, 1]
    norm = np.clip(diff * 4.0, 0.0, 1.0)
    cmap = plt.get_cmap("inferno")
    rgba = cmap(norm)
    rgb = (rgba[:, :, :3] * UINT8_MAX).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def render_latent_histogram_fig(latents: torch.Tensor) -> Figure:
    """Render latent distribution histogram overlaid with standard normal N(0, 1)."""
    vals = latents.detach().float().cpu().numpy().ravel()
    fig, ax = plt.subplots(figsize=(5.5, 3.4), dpi=DEFAULT_DPI)
    ax.hist(vals, bins=60, density=True, alpha=0.65, color="#10b981", label="Latent values")
    xs = np.linspace(-NORMAL_PDF_X_RANGE, NORMAL_PDF_X_RANGE, 250)
    pdf = np.exp(-0.5 * xs**2) / np.sqrt(2.0 * np.pi)
    ax.plot(xs, pdf, "k--", linewidth=1.6, label="N(0, 1) prior")
    ax.set_title("Latent Distribution vs N(0, 1)")
    ax.set_xlabel("Latent value")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def build_noise_sweep_df(
    sigmas: list[float],
    psnrs: list[float],
    ssims: list[float],
) -> pd.DataFrame:
    """Construct a tidy DataFrame for PSNR/SSIM vs latent noise sigma."""
    return pd.DataFrame(
        {
            "sigma": [round(float(s), 4) for s in sigmas],
            "psnr_db": [round(float(p), 3) for p in psnrs],
            "ssim": [round(float(s), 4) for s in ssims],
        }
    )


def render_noise_sweep_fig(df: pd.DataFrame) -> Figure:
    """Plot dual-axis PSNR (dB) and SSIM degradation vs injected noise sigma."""
    fig, ax1 = plt.subplots(figsize=(5.5, 3.4), dpi=DEFAULT_DPI)
    ax1.plot(df["sigma"], df["psnr_db"], marker="o", color="#2563eb", label="PSNR (dB)")
    ax1.set_xlabel("Noise sigma (x latent std)")
    ax1.set_ylabel("PSNR (dB)", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(df["sigma"], df["ssim"], marker="s", linestyle="--", color="#dc2626", label="SSIM")
    ax2.set_ylabel("SSIM", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax2.set_ylim(0.0, 1.05)

    ax1.set_title("VAE Reconstruction vs Latent Noise")
    fig.tight_layout()
    return fig
