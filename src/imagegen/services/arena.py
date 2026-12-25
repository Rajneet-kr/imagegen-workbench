"""Architecture Arena service running matched stimuli across VAE, GAN, and Diffusion."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from imagegen.contracts import (
    Category,
    GenerationRequest,
    GenerationResult,
    ModelId,
    ProfileId,
    SchedulerId,
)
from imagegen.latent import inject_gaussian_noise, sample_standard_normal
from imagegen.manager import ModelManager
from imagegen.metrics import ClipScorer, color_entropy, laplacian_variance
from imagegen.optimization import precision_scope
from imagegen.services.synthesis import SynthesisService
from imagegen.settings import ModelsRegistry
from imagegen.storage import JsonlMirror, RunRepo, TelemetryRepo, save_run_images
from imagegen.telemetry import TelemetryCollector

DEFAULT_ARENA_ORDER = (
    ModelId.SD15,
    ModelId.SDXL_TURBO,
    ModelId.BIGGAN_DEEP_256,
    ModelId.VAE_SD15,
)


@dataclass(frozen=True)
class ArenaColumnResult:
    """Single model column output and metrics in Architecture Arena."""

    model_id: ModelId
    images: list[Image.Image]
    captions: list[str]
    result: GenerationResult | None
    latency_ms: float | None
    peak_vram_mib: float | None
    sharpness: float | None
    color_entropy_bits: float | None
    clip_score: float | None
    native_res: str
    params_summary: str


@dataclass(frozen=True)
class ArenaRunOutcome:
    """Aggregated matched-stimulus Arena output across all selected models."""

    columns: list[ArenaColumnResult]
    table: pd.DataFrame
    matched_stimulus_summary: str


def _default_reference_image(seed: int, size: int = 512) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    r = ((xx / max(1, size - 1)) * 255.0).astype(np.uint8)
    g = ((yy / max(1, size - 1)) * 255.0).astype(np.uint8)
    b = rng.integers(40, 215, size=(size, size), dtype=np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")


def _load_pils(paths: list[str]) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    for p in paths:
        path = Path(p)
        if path.is_file():
            with Image.open(path) as im:
                imgs.append(im.convert("RGB"))
    return imgs


class ArenaService:
    """Runs matched-stimulus cross-architecture comparison (VAE, BigGAN, SD1.5, SDXL-Turbo)."""

    def __init__(  # noqa: PLR0913
        self,
        manager: ModelManager,
        synthesis: SynthesisService,
        clip_scorer: ClipScorer,
        *,
        run_repo: RunRepo,
        telemetry_repo: TelemetryRepo,
        jsonl_mirror: JsonlMirror,
        artifacts_dir: Path,
        categories: dict[Category, dict[str, Any]],
        models_registry: ModelsRegistry,
    ) -> None:
        self._manager = manager
        self._synthesis = synthesis
        self._clip = clip_scorer
        self._run_repo = run_repo
        self._telemetry_repo = telemetry_repo
        self._jsonl = jsonl_mirror
        self._artifacts_dir = Path(artifacts_dir)
        self._categories = categories
        self._registry = models_registry

    def run(  # noqa: PLR0913
        self,
        *,
        category: Category,
        prompt: str,
        imagenet_class: str | int,
        seed: int = 42,
        models: list[ModelId] | None = None,
        reference_image: Image.Image | None = None,
        use_sd15_as_vae_ref: bool = False,
        sd15_steps: int = 25,
        sd15_cfg: float = 7.5,
        biggan_truncation: float = 0.6,
        compute_clip: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> ArenaRunOutcome:
        """Execute selected architectures sequentially and compute comparable metrics."""
        selected = models if models is not None else list(DEFAULT_ARENA_ORDER)
        ordered = [m for m in DEFAULT_ARENA_ORDER if m in selected]
        for m in selected:
            if m not in ordered:
                ordered.append(m)

        columns: list[ArenaColumnResult] = []
        sd15_first_image: Image.Image | None = None
        total = max(1, len(ordered))

        for idx, model_id in enumerate(ordered):
            if progress_cb is not None:
                progress_cb(idx / total, f"Running {model_id.value}...")

            if model_id == ModelId.VAE_SD15:
                ref_img = (
                    sd15_first_image
                    if (use_sd15_as_vae_ref and sd15_first_image is not None)
                    else (
                        reference_image.convert("RGB").resize((512, 512))
                        if reference_image is not None
                        else _default_reference_image(seed)
                    )
                )
                col = self._run_honest_vae(
                    category=category,
                    prompt=prompt,
                    seed=seed,
                    ref_image=ref_img,
                    compute_clip=compute_clip,
                )
            else:
                col = self._run_generative_model(
                    model_id=model_id,
                    category=category,
                    prompt=prompt,
                    imagenet_class=imagenet_class,
                    seed=seed,
                    sd15_steps=sd15_steps,
                    sd15_cfg=sd15_cfg,
                    biggan_truncation=biggan_truncation,
                    compute_clip=compute_clip,
                )
                if model_id == ModelId.SD15 and col.images:
                    sd15_first_image = col.images[0]
            columns.append(col)

        if progress_cb is not None:
            progress_cb(1.0, "Done")

        rows = [
            {
                "model": col.model_id.value,
                "status": col.result.status if col.result else "error",
                "latency_ms": round(col.latency_ms, 1) if col.latency_ms is not None else None,
                "peak_vram_mib": (
                    round(col.peak_vram_mib, 1) if col.peak_vram_mib is not None else None
                ),
                "sharpness": round(col.sharpness, 2) if col.sharpness is not None else None,
                "color_entropy": (
                    round(col.color_entropy_bits, 3) if col.color_entropy_bits is not None else None
                ),
                "clip_score": round(col.clip_score, 4) if col.clip_score is not None else None,
                "native_res": col.native_res,
                "params": col.params_summary,
            }
            for col in columns
        ]
        cat_spec = self._categories.get(category, {})
        expected_note = cat_spec.get("biggan", {}).get("note", "")
        summary = (
            f"**Matched stimulus:** Diffusion prompt = `{prompt}` | "
            f"BigGAN ImageNet class = `{imagenet_class}` | Seed = `{seed}`. "
            + (f"*{expected_note}*" if expected_note else "")
        )
        return ArenaRunOutcome(
            columns=columns, table=pd.DataFrame(rows), matched_stimulus_summary=summary
        )

    def _run_generative_model(  # noqa: PLR0913
        self,
        *,
        model_id: ModelId,
        category: Category,
        prompt: str,
        imagenet_class: str | int,
        seed: int,
        sd15_steps: int,
        sd15_cfg: float,
        biggan_truncation: float,
        compute_clip: bool,
    ) -> ArenaColumnResult:
        run_id = f"arena-{uuid.uuid4().hex[:10]}"
        if model_id == ModelId.BIGGAN_DEEP_256:
            profile = ProfileId.P1
            steps, cfg, res_px = 1, 0.0, 256
            params = f"psi={biggan_truncation}, class={imagenet_class}"
        elif model_id == ModelId.SDXL_TURBO:
            profile = ProfileId.P3
            steps, cfg, res_px = 2, 0.0, 512
            params = "steps=2, cfg=0.0, P3"
        else:
            profile = ProfileId.P2
            steps, cfg, res_px = sd15_steps, sd15_cfg, 512
            params = f"steps={steps}, cfg={cfg}, dpmpp_2m"

        req = GenerationRequest(
            request_id=run_id,
            category=category,
            model_id=model_id,
            profile=profile,
            prompt=prompt,
            imagenet_class=imagenet_class,
            truncation=biggan_truncation,
            seed=seed,
            steps=steps,
            cfg=cfg,
            scheduler=SchedulerId.DPMPP_2M,
            width=res_px,
            height=res_px,
            compute_clip=compute_clip,
        )
        res = self._synthesis.generate(req)
        imgs = _load_pils(res.image_paths)
        primary = imgs[0] if imgs else None

        sharp = laplacian_variance(primary) if primary is not None else None
        entropy = color_entropy(primary) if primary is not None else None
        clip_val = (
            self._clip.clip_text_image_score(primary, prompt)
            if (compute_clip and primary is not None and prompt)
            else None
        )
        tel = res.telemetry
        lat = (tel.latency_ms if tel.latency_ms is not None else tel.wall_ms) if tel else None
        peak = tel.torch_alloc_peak_mib if tel else None
        captions = [f"{model_id.value} ({res.effective_width}x{res.effective_height})"] * len(imgs)

        return ArenaColumnResult(
            model_id=model_id,
            images=imgs,
            captions=captions,
            result=res,
            latency_ms=lat,
            peak_vram_mib=peak,
            sharpness=sharp,
            color_entropy_bits=entropy,
            clip_score=clip_val,
            native_res=f"{res.effective_width}x{res.effective_height}",
            params_summary=params,
        )

    def _run_honest_vae(
        self,
        *,
        category: Category,
        prompt: str,
        seed: int,
        ref_image: Image.Image,
        compute_clip: bool,
    ) -> ArenaColumnResult:
        run_id = f"arena-{uuid.uuid4().hex[:10]}"
        req = GenerationRequest(
            request_id=run_id,
            category=category,
            model_id=ModelId.VAE_SD15,
            profile=ProfileId.P2,
            prompt=prompt,
            seed=seed,
            steps=1,
            width=ref_image.width,
            height=ref_image.height,
        )

        imgs: list[Image.Image] = []
        captions = [
            "VAE (a) Reference Reconstruction",
            "VAE (b) Prior Sample z ~ N(0, I)",
            "VAE (c) Latent + Noise (sigma=0.75)",
        ]
        snap = None
        applied = None
        status = "ok"
        err: str | None = None

        try:
            with self._manager.lease(ModelId.VAE_SD15, ProfileId.P2) as engine:
                applied = engine.applied_profile
                with (
                    precision_scope(ProfileId.P2),
                    TelemetryCollector(stage="generate", num_steps=3) as tc,
                ):
                    recon_img, z_ref, _ = engine.roundtrip(ref_image, use_mean=True, seed=seed)
                    z_prior = sample_standard_normal(tuple(z_ref.shape), seed=seed)
                    prior_img, _ = engine.decode_latent(z_prior)
                    z_noisy = inject_gaussian_noise(z_ref, sigma=0.75, seed=seed)
                    noisy_img, _ = engine.decode_latent(z_noisy)
                snap = tc.snapshot
                imgs = [recon_img, prior_img, noisy_img]
        except Exception as exc:
            status = "error"
            err = f"{type(exc).__name__}: {exc}"

        created_at = datetime.now(UTC)
        saved = (
            save_run_images(imgs, req, self._artifacts_dir, run_id, created_at=created_at)
            if imgs
            else []
        )
        res = GenerationResult(
            run_id=run_id,
            request=req,
            status=status,  # type: ignore[arg-type]
            degradations=[],
            applied_profile=applied,
            effective_width=ref_image.width,
            effective_height=ref_image.height,
            effective_steps=3,
            image_paths=[str(s.path) for s in saved],
            telemetry=snap,
            error=err,
            created_at=created_at,
            prompt_hash=req.prompt_hash(),
            library_versions={"torch": torch.__version__},
        )
        self._run_repo.save_run(res, saved_images=saved)
        if snap is not None:
            self._telemetry_repo.save_snapshot(run_id, snap)
        self._jsonl.append_run(res)

        primary = imgs[0] if imgs else None
        sharp = laplacian_variance(primary) if primary is not None else None
        entropy = color_entropy(primary) if primary is not None else None
        clip_val = (
            self._clip.clip_text_image_score(primary, prompt)
            if (compute_clip and primary is not None and prompt)
            else None
        )
        lat = (snap.latency_ms if snap.latency_ms is not None else snap.wall_ms) if snap else None
        peak = snap.torch_alloc_peak_mib if snap else None

        return ArenaColumnResult(
            model_id=ModelId.VAE_SD15,
            images=imgs,
            captions=captions[: len(imgs)],
            result=res,
            latency_ms=lat,
            peak_vram_mib=peak,
            sharpness=sharp,
            color_entropy_bits=entropy,
            clip_score=clip_val,
            native_res=f"{ref_image.width}x{ref_image.height}",
            params_summary="mean + prior N(0,I) + noisy(0.75)",
        )
