"""Dependency-injected model loader factories for ModelManager."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from diffusers import (
    AutoencoderKL,
    AutoPipelineForText2Image,
    StableDiffusionPipeline,
)
from pytorch_pretrained_biggan import BigGAN

from imagegen.contracts import ModelId, ProfileId
from imagegen.engines import (
    BigGanEngine,
    ImageEngine,
    SD15Engine,
    SdxlTurboEngine,
    VaeEngine,
)
from imagegen.manager.model_manager import LoaderFactory
from imagegen.optimization import apply_profile, get_profile_spec
from imagegen.settings import AppSettings, ModelsRegistry, ProfileSpec


def build_vram_estimates(
    registry: ModelsRegistry,
) -> dict[tuple[ModelId, ProfileId], float]:
    """Flatten configs/models.yaml vram_estimate_mib into (ModelId, ProfileId) keys."""
    estimates: dict[tuple[ModelId, ProfileId], float] = {}
    for model_id, entry in registry.models.items():
        for prof_str, mib in entry.vram_estimate_mib.items():
            estimates[(model_id, ProfileId(prof_str))] = float(mib)
    return estimates


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    return torch.float32


@dataclass(frozen=True)
class _LoaderCtx:
    settings: AppSettings
    registry: ModelsRegistry
    profiles: dict[ProfileId, ProfileSpec]
    hub_cache: Path
    offline_fn: Callable[[], bool] | None = None

    def is_offline(self) -> bool:
        if self.offline_fn is not None:
            return self.offline_fn()
        return self.settings.offline or os.environ.get("HF_HUB_OFFLINE", "0") == "1"


def _load_vae(ctx: _LoaderCtx, model_id: ModelId, profile_id: ProfileId) -> ImageEngine:
    entry = ctx.registry.models[model_id]
    spec = get_profile_spec(profile_id, ctx.profiles)
    dtype = _resolve_dtype(spec.dtype)

    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "local_files_only": ctx.is_offline(),
        "cache_dir": ctx.hub_cache,
    }
    if entry.subfolder:
        kwargs["subfolder"] = entry.subfolder
    if model_id == ModelId.VAE_SD15 and dtype == torch.float16:
        kwargs["variant"] = "fp16"

    vae = AutoencoderKL.from_pretrained(entry.repo, **kwargs)
    applied = apply_profile(vae, profile_id, profiles=ctx.profiles)
    if applied.cpu_offload == "none" and torch.cuda.is_available():
        vae.to("cuda")
    vae.eval()
    return VaeEngine(
        model_id,
        vae,
        applied,
        offload_active=(applied.cpu_offload != "none"),
    )


def _load_biggan(ctx: _LoaderCtx, profile_id: ProfileId) -> ImageEngine:
    entry = ctx.registry.models[ModelId.BIGGAN_DEEP_256]
    spec = get_profile_spec(profile_id, ctx.profiles)
    dtype = _resolve_dtype(spec.dtype)

    local_dir = entry.local_dir
    has_local = local_dir is not None and (local_dir / "config.json").is_file()
    source = str(local_dir) if has_local else entry.repo
    model = BigGAN.from_pretrained(source)
    if dtype == torch.float16:
        model = model.half()
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    applied = apply_profile(model, profile_id, profiles=ctx.profiles)
    return BigGanEngine(model, applied, models_registry=ctx.registry)


def _load_sd15(ctx: _LoaderCtx, profile_id: ProfileId) -> ImageEngine:
    entry = ctx.registry.models[ModelId.SD15]
    spec = get_profile_spec(profile_id, ctx.profiles)
    dtype = _resolve_dtype(spec.dtype)

    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "safety_checker": None,
        "requires_safety_checker": False,
        "local_files_only": ctx.is_offline(),
        "cache_dir": ctx.hub_cache,
    }
    if dtype == torch.float16:
        kwargs["variant"] = "fp16"

    pipe = StableDiffusionPipeline.from_pretrained(entry.repo, **kwargs)
    applied = apply_profile(pipe, profile_id, profiles=ctx.profiles)
    if applied.cpu_offload == "none" and torch.cuda.is_available():
        pipe.to("cuda")
    return SD15Engine(pipe, applied, offload_active=(applied.cpu_offload != "none"))


def _load_sdxl_turbo(ctx: _LoaderCtx, profile_id: ProfileId) -> ImageEngine:
    entry = ctx.registry.models[ModelId.SDXL_TURBO]
    vae_id = entry.vae_override or ModelId.VAE_SDXL_FIX
    vae_entry = ctx.registry.models[vae_id]
    spec = get_profile_spec(profile_id, ctx.profiles)
    dtype = _resolve_dtype(spec.dtype)
    offline = ctx.is_offline()

    vae_fix = AutoencoderKL.from_pretrained(
        vae_entry.repo,
        torch_dtype=dtype,
        local_files_only=offline,
        cache_dir=ctx.hub_cache,
    )
    pipe_kwargs: dict[str, Any] = {
        "vae": vae_fix,
        "torch_dtype": dtype,
        "local_files_only": offline,
        "cache_dir": ctx.hub_cache,
    }
    if dtype == torch.float16:
        pipe_kwargs["variant"] = "fp16"

    pipe = AutoPipelineForText2Image.from_pretrained(entry.repo, **pipe_kwargs)
    applied = apply_profile(pipe, profile_id, profiles=ctx.profiles)
    if applied.cpu_offload == "none" and torch.cuda.is_available():
        pipe.to("cuda")
    return SdxlTurboEngine(pipe, applied, offload_active=(applied.cpu_offload != "none"))


def build_default_loaders(
    settings: AppSettings,
    registry: ModelsRegistry,
    profiles: dict[ProfileId, ProfileSpec],
    *,
    offline_fn: Callable[[], bool] | None = None,
) -> dict[ModelId, LoaderFactory]:
    """Construct DI loader factories for all registered models."""
    os.environ.setdefault("HF_HOME", str(settings.paths.hf_home))
    hub_cache = Path(settings.paths.hf_home) / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)
    ctx = _LoaderCtx(
        settings=settings,
        registry=registry,
        profiles=profiles,
        hub_cache=hub_cache,
        offline_fn=offline_fn,
    )
    return {
        ModelId.VAE_SD15: lambda p: _load_vae(ctx, ModelId.VAE_SD15, p),
        ModelId.VAE_SDXL_FIX: lambda p: _load_vae(ctx, ModelId.VAE_SDXL_FIX, p),
        ModelId.BIGGAN_DEEP_256: lambda p: _load_biggan(ctx, p),
        ModelId.SD15: lambda p: _load_sd15(ctx, p),
        ModelId.SDXL_TURBO: lambda p: _load_sdxl_turbo(ctx, p),
    }
