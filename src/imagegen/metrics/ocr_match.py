"""Optional CPU OCR wrapper using rapidocr-onnxruntime and rapidfuzz."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from rapidfuzz import fuzz

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None  # type: ignore[assignment,misc]

MAX_RATIO_SCALE = 100.0
MIN_OCR_TUPLE_LEN = 2


def _default_ocr_engine() -> Any | None:
    if RapidOCR is None:
        return None
    try:
        return RapidOCR()
    except Exception:
        return None


def _extract_texts(raw_output: Any) -> list[str]:
    if raw_output is None:
        return []
    entries = raw_output[0] if isinstance(raw_output, tuple) and raw_output else raw_output
    if not entries:
        return []
    texts: list[str] = []
    for item in entries:
        if isinstance(item, str) and item.strip():
            texts.append(item.strip())
        elif isinstance(item, (list, tuple)):
            if len(item) >= MIN_OCR_TUPLE_LEN and isinstance(item[1], str) and item[1].strip():
                texts.append(item[1].strip())
            elif len(item) >= 1 and isinstance(item[0], str) and item[0].strip():
                texts.append(item[0].strip())
    return texts


def ocr_text_match(
    img: Image.Image,
    target_texts: list[str] | str,
    *,
    ocr_engine: Any = None,
) -> float | None:
    """Compute normalized Levenshtein match ratio in [0.0, 1.0], or None if OCR unavailable."""
    targets = [target_texts] if isinstance(target_texts, str) else list(target_texts)
    cleaned_targets = [t.strip().lower() for t in targets if t.strip()]
    if not cleaned_targets:
        return None

    engine = ocr_engine if ocr_engine is not None else _default_ocr_engine()
    if engine is None:
        return None

    arr = np.asarray(img.convert("RGB"))
    raw = engine(arr)
    detected_lines = _extract_texts(raw)
    if not detected_lines:
        return 0.0

    joined = " ".join(detected_lines).lower()
    candidates = [joined, *[line.lower() for line in detected_lines]]
    best_score = 0.0
    for target in cleaned_targets:
        for cand in candidates:
            ratio = float(fuzz.ratio(target, cand)) / MAX_RATIO_SCALE
            best_score = max(best_score, ratio)
    return best_score
