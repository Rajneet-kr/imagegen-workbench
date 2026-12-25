"""Full-reference reconstruction quality metrics (PSNR and SSIM)."""

from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PIXEL_RANGE = 255


def _to_matched_rgb_arrays(
    img_a: Image.Image,
    img_b: Image.Image,
) -> tuple[np.ndarray, np.ndarray]:
    rgb_a = img_a.convert("RGB")
    rgb_b = img_b.convert("RGB")
    if rgb_b.size != rgb_a.size:
        rgb_b = rgb_b.resize(rgb_a.size, Image.Resampling.BILINEAR)
    return np.asarray(rgb_a, dtype=np.uint8), np.asarray(rgb_b, dtype=np.uint8)


def compute_psnr(img_a: Image.Image, img_b: Image.Image) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB); returns inf for identical images."""
    arr_a, arr_b = _to_matched_rgb_arrays(img_a, img_b)
    if np.array_equal(arr_a, arr_b):
        return float("inf")
    return float(peak_signal_noise_ratio(arr_a, arr_b, data_range=PIXEL_RANGE))


def compute_ssim(img_a: Image.Image, img_b: Image.Image) -> float:
    """Compute Structural Similarity Index (SSIM in [-1, 1], 1.0 for identical)."""
    arr_a, arr_b = _to_matched_rgb_arrays(img_a, img_b)
    if np.array_equal(arr_a, arr_b):
        return 1.0
    return float(structural_similarity(arr_a, arr_b, channel_axis=2, data_range=PIXEL_RANGE))
