"""Artifact image persistence and PNG tEXt metadata round-trip."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, PngImagePlugin

from imagegen.contracts import GenerationRequest

PNG_REQUEST_TEXT_KEY = "imagegen.request"


@dataclass(frozen=True)
class SavedImage:
    """Metadata for an artifact PNG written to disk."""

    image_id: str
    run_id: str
    idx: int
    path: Path
    sha256: str
    width: int
    height: int


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_file_sha256 = compute_sha256


def save_run_images(
    images: list[Image.Image],
    request: GenerationRequest,
    artifacts_dir: Path,
    run_id: str,
    *,
    created_at: datetime | None = None,
) -> list[SavedImage]:
    """Save generated PIL images under artifacts/images/<yyyy-mm>/ with PNG tEXt metadata."""
    dt = created_at if created_at is not None else datetime.now(UTC)
    month_dir = Path(artifacts_dir) / "images" / f"{dt:%Y-%m}"
    month_dir.mkdir(parents=True, exist_ok=True)

    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text(PNG_REQUEST_TEXT_KEY, request.model_dump_json())

    saved: list[SavedImage] = []
    for idx, img in enumerate(images):
        out_path = month_dir / f"{run_id}_{idx}.png"
        img.save(out_path, format="PNG", pnginfo=pnginfo)
        saved.append(
            SavedImage(
                image_id=f"{run_id}_{idx}",
                run_id=run_id,
                idx=idx,
                path=out_path,
                sha256=_file_sha256(out_path),
                width=img.width,
                height=img.height,
            )
        )
    return saved


def read_request_metadata(image_path: Path) -> GenerationRequest | None:
    """Read and validate embedded GenerationRequest from a PNG tEXt chunk."""
    with Image.open(image_path) as img:
        raw = img.info.get(PNG_REQUEST_TEXT_KEY)
    if not raw:
        return None
    return GenerationRequest.model_validate_json(str(raw))
