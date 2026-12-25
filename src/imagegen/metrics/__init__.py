"""Pure reconstruction, no-reference proxy, OCR, and CLIP metrics."""

from imagegen.metrics.aggregate import compute_image_proxies, evaluate_proxies
from imagegen.metrics.clip_score import ClipScorer, resolve_clip_device
from imagegen.metrics.ocr_match import ocr_text_match
from imagegen.metrics.proxies import (
    check_nan_or_constant,
    color_entropy,
    edge_density,
    hough_line_dominance,
    laplacian_variance,
    saturation_stats,
)
from imagegen.metrics.reconstruction import compute_psnr, compute_ssim

__all__ = [
    "ClipScorer",
    "check_nan_or_constant",
    "color_entropy",
    "compute_image_proxies",
    "compute_psnr",
    "compute_ssim",
    "edge_density",
    "evaluate_proxies",
    "hough_line_dominance",
    "laplacian_variance",
    "ocr_text_match",
    "resolve_clip_device",
    "saturation_stats",
]
