"""Aggregate proxy evaluation against metric_thresholds.yaml."""

from __future__ import annotations

from typing import Any, Literal

from PIL import Image

from imagegen.contracts import Category
from imagegen.metrics.clip_score import ClipScorer
from imagegen.metrics.ocr_match import ocr_text_match
from imagegen.metrics.proxies import (
    check_nan_or_constant,
    color_entropy,
    edge_density,
    hough_line_dominance,
    laplacian_variance,
    saturation_stats,
)

ProxyFlag = Literal["pass", "warn", "fail"]
BOOL_TRUE_THRESHOLD = 0.5


def compute_image_proxies(  # noqa: PLR0913
    img: Image.Image,
    *,
    category: Category | str | None = None,
    prompt: str = "",
    target_texts: list[str] | None = None,
    sub_prompts: list[str] | None = None,
    clip_scorer: ClipScorer | None = None,
    ocr_engine: Any = None,
) -> dict[str, float]:
    """Compute all no-reference, OCR, and optional CLIP proxies for an image."""
    sat = saturation_stats(img)
    cat_val = category.value if isinstance(category, Category) else (category or "")
    proxies: dict[str, float] = {
        "sharpness_lapvar": laplacian_variance(img),
        "color_entropy": color_entropy(img),
        "edge_density": edge_density(img),
        "hough_dominance": hough_line_dominance(img),
        "saturation_mean": sat["mean"],
        "saturation_std": sat["std"],
        "saturation_clipped_frac": sat["clipped_frac"],
        "is_constant_or_nan": 1.0 if check_nan_or_constant(img) else 0.0,
    }
    if clip_scorer is not None and prompt.strip():
        proxies["clip_score"] = clip_scorer.clip_text_image_score(img, prompt)
        if sub_prompts:
            attr_scores = clip_scorer.clip_attribute_scores(img, sub_prompts)
            if attr_scores:
                proxies["clip_attribute_min"] = min(attr_scores.values())
                for idx, (_, score) in enumerate(attr_scores.items()):
                    proxies[f"clip_attr_{idx}"] = score
    if (cat_val == Category.TYPOGRAPHY.value or target_texts) and target_texts:
        ocr_ratio = ocr_text_match(img, target_texts, ocr_engine=ocr_engine)
        if ocr_ratio is not None:
            proxies["ocr_ratio"] = ocr_ratio
    return proxies


def _classify_scalar(value: float, rule: dict[str, Any]) -> ProxyFlag:
    fail_below = rule.get("fail_below")
    if fail_below is not None and value < float(fail_below):
        return "fail"
    fail_above = rule.get("fail_above")
    if fail_above is not None and value > float(fail_above):
        return "fail"
    warn_below = rule.get("warn_below")
    if warn_below is not None and value < float(warn_below):
        return "warn"
    warn_above = rule.get("warn_above")
    if warn_above is not None and value > float(warn_above):
        return "warn"
    return "pass"


def evaluate_proxies(
    proxies: dict[str, float],
    category: Category | str | None = None,
    thresholds: dict[str, Any] | None = None,
) -> tuple[dict[str, ProxyFlag], list[str]]:
    """Evaluate proxy metrics against metric_thresholds.yaml.

    Returns (proxy_flags, suggested_codes). Suggestions are advisory only and
    must never be treated as confirmed defect codes without explicit auditor action.
    """
    rules = (thresholds or {}).get("proxies", {})
    cat_val = category.value if isinstance(category, Category) else (category or "")

    flags: dict[str, ProxyFlag] = {}
    suggested_codes: list[str] = []

    for metric_name, rule in rules.items():
        if not isinstance(rule, dict) or metric_name not in proxies:
            continue
        allowed_cats = rule.get("applies_to_categories")
        if allowed_cats and cat_val not in allowed_cats:
            continue

        value = float(proxies[metric_name])
        if metric_name == "is_constant_or_nan":
            flag: ProxyFlag = "fail" if value >= BOOL_TRUE_THRESHOLD else "pass"
        else:
            flag = _classify_scalar(value, rule)

        flags[metric_name] = flag
        if flag == "fail":
            code = rule.get("suggest_on_fail")
            if isinstance(code, str) and code and code not in suggested_codes:
                suggested_codes.append(code)

    return flags, suggested_codes
