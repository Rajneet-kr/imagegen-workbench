"""No-reference image quality proxy metrics."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

RGB_BINS = 8
BIN_SHIFT = 5  # 256 / 8 = 32 = 2^5
CANNY_LOW = 80
CANNY_HIGH = 160
HOUGH_THRESHOLD = 25
HOUGH_MIN_LINE_LENGTH = 20
HOUGH_MAX_LINE_GAP = 8
ORIENTATION_BIN_DEG = 5.0
ORIENTATION_BINS = 36  # 180 / 5
TOP_ORIENTATIONS = 2
MAX_SATURATION_BYTE = 255.0
SATURATION_CLIP_THRESHOLD = 0.95
CONSTANT_STD_EPS = 1e-3
MIN_HOUGH_PIXELS = 1e-6


def laplacian_variance(img: Image.Image) -> float:
    """Compute variance of the Laplacian as a sharpness/blur proxy."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def color_entropy(img: Image.Image) -> float:
    """Compute Shannon entropy (bits) of the joint 8x8x8 quantized RGB histogram."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    quant = (arr >> BIN_SHIFT).astype(np.int32)
    flat_idx = (
        quant[:, :, 0] * (RGB_BINS * RGB_BINS) + quant[:, :, 1] * RGB_BINS + quant[:, :, 2]
    ).ravel()
    counts = np.bincount(flat_idx, minlength=RGB_BINS**3)
    probs = counts[counts > 0].astype(np.float64) / float(flat_idx.size)
    return float(-np.sum(probs * np.log2(probs)))


def edge_density(img: Image.Image) -> float:
    """Compute Canny edge pixel fraction in [0.0, 1.0]."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    return float(np.count_nonzero(edges)) / float(edges.size)


def hough_line_dominance(img: Image.Image) -> float:
    """Return fraction of Hough line length in the top-2 orientation bins (0..1)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LINE_LENGTH,
        maxLineGap=HOUGH_MAX_LINE_GAP,
    )
    if lines is None or len(lines) == 0:
        return 0.0
    hist = np.zeros(ORIENTATION_BINS, dtype=np.float64)
    for segment in lines.reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in segment)
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length <= MIN_HOUGH_PIXELS:
            continue
        angle_deg = float(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180.0
        bin_idx = int(angle_deg / ORIENTATION_BIN_DEG) % ORIENTATION_BINS
        hist[bin_idx] += length
    total_len = float(hist.sum())
    if total_len <= MIN_HOUGH_PIXELS:
        return 0.0
    top_sum = float(np.sort(hist)[-TOP_ORIENTATIONS:].sum())
    return min(1.0, top_sum / total_len)


def saturation_stats(img: Image.Image) -> dict[str, float]:
    """Compute mean, std, and clipped fraction of HSV saturation in [0.0, 1.0]."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float64) / MAX_SATURATION_BYTE
    clipped = float(np.mean(sat >= SATURATION_CLIP_THRESHOLD))
    return {
        "mean": float(np.mean(sat)),
        "std": float(np.std(sat)),
        "clipped_frac": clipped,
    }


def check_nan_or_constant(img: Image.Image | np.ndarray) -> bool:
    """Return True if an image contains non-finite values or has near-zero variance."""
    arr = (
        np.asarray(img.convert("RGB"), dtype=np.float32)
        if isinstance(img, Image.Image)
        else np.asarray(img, dtype=np.float32)
    )
    if arr.size == 0 or not np.isfinite(arr).all():
        return True
    return float(np.std(arr)) < CONSTANT_STD_EPS
