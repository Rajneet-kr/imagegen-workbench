"""Request schemas for synthesis, latent exploration, and benchmarking."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from imagegen.contracts.enums import Category, ModelId, ProfileId, SchedulerId


class Base(BaseModel):
    """Strict Pydantic v2 base rejecting unexpected extra fields."""

    model_config = ConfigDict(extra="forbid")


class GenerationRequest(Base):
    """Single synthesis request passed from UI/CLI to services and engines."""

    request_id: str
    category: Category
    model_id: ModelId
    profile: ProfileId = ProfileId.P2
    prompt: str | None = None
    negative_prompt: str | None = None
    imagenet_class: str | int | None = None
    truncation: float = Field(0.5, ge=0.1, le=1.0)
    seed: int = 42
    steps: int = Field(25, ge=1, le=100)
    cfg: float = Field(7.5, ge=0.0, le=20.0)
    scheduler: SchedulerId = SchedulerId.DPMPP_2M
    width: int = Field(512, ge=256, le=768, multiple_of=8)
    height: int = Field(512, ge=256, le=768, multiple_of=8)
    num_images: int = Field(1, ge=1, le=4)
    init_latents_ref: str | None = None
    offline: bool = False
    compute_clip: bool = True
    compute_ocr: bool = False

    def prompt_hash(self) -> str:
        """Compute deterministic SHA-256 over all generation parameters."""
        payload = {
            "category": self.category.value,
            "model_id": self.model_id.value,
            "profile": self.profile.value,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "imagenet_class": self.imagenet_class,
            "truncation": self.truncation,
            "seed": self.seed,
            "steps": self.steps,
            "cfg": self.cfg,
            "scheduler": self.scheduler.value,
            "width": self.width,
            "height": self.height,
            "num_images": self.num_images,
            "init_latents_ref": self.init_latents_ref,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class VaeRoundtripRequest(Base):
    """Latent explorer request for autoencoder reconstruction, noise sweep, and SLERP."""

    request_id: str
    model_id: ModelId = ModelId.VAE_SD15
    image_path: str
    use_mean: bool = True
    noise_sigma: float = Field(0.0, ge=0.0, le=2.0)
    noise_sigmas: list[float] = Field(default_factory=lambda: [0.0, 0.1, 0.25, 0.5, 1.0, 1.5])
    partner_image_path: str | None = None
    slerp_t: float = Field(0.5, ge=0.0, le=1.0)
    slerp_steps: int = Field(5, ge=2, le=12)
    seed: int = 42


class GanSweepRequest(Base):
    """Latent explorer request for BigGAN truncation sweep and seed/class interpolation."""

    request_id: str
    model_id: ModelId = ModelId.BIGGAN_DEEP_256
    imagenet_class: str | int = 292
    partner_class: str | int | None = None
    seed: int = 42
    partner_seed: int = 1234
    psi_min: float = Field(0.2, ge=0.1, le=1.0)
    psi_max: float = Field(1.0, ge=0.1, le=1.0)
    psi_steps: int = Field(6, ge=2, le=12)
    n_interp: int = Field(6, ge=2, le=16)


class DiffusionInterpRequest(Base):
    """Latent explorer request for diffusion initial-noise SLERP interpolation."""

    request_id: str
    model_id: ModelId = ModelId.SD15
    profile: ProfileId = ProfileId.P2
    prompt: str
    seed_a: int = 42
    seed_b: int = 1234
    n_steps_interp: int = Field(6, ge=2, le=16)
    scheduler: SchedulerId = SchedulerId.DDIM
    steps: int = Field(25, ge=1, le=100)
    cfg: float = Field(7.5, ge=0.0, le=20.0)
    width: int = Field(512, ge=256, le=768, multiple_of=8)
    height: int = Field(512, ge=256, le=768, multiple_of=8)


ExplorerRequest = VaeRoundtripRequest | GanSweepRequest | DiffusionInterpRequest


class BenchmarkRequest(Base):
    """CLI / UI request to run the reproducible benchmark matrix."""

    benchmark_id: str
    config_path: str = "configs/benchmark_matrix.yaml"
    only: Literal["all", "latency", "quality", "vae", "ablations"] = "all"
    resume_id: str | None = None
    offline: bool = False
    dry_run: bool = False
    force: bool = False
