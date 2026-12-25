"""Optimization profile application for Diffusers pipelines (P0..P3, P1b)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0

from imagegen.contracts import AppliedProfile, ProfileId
from imagegen.settings import ProfileSpec, load_profiles

_BUILTIN_PROFILES: dict[ProfileId, ProfileSpec] = {
    ProfileId.P0: ProfileSpec(
        name="Baseline FP32",
        dtype="fp32",
        tf32_matmul=False,
        tf32_cudnn=False,
        matmul_precision="highest",
        attention="vanilla",
        vae_slicing=False,
        vae_tiling=False,
        cpu_offload="none",
    ),
    ProfileId.P1B: ProfileSpec(
        name="FP32 + TF32 (ablation)",
        dtype="fp32",
        tf32_matmul=True,
        tf32_cudnn=True,
        matmul_precision="high",
        attention="vanilla",
        vae_slicing=False,
        vae_tiling=False,
        cpu_offload="none",
    ),
    ProfileId.P1: ProfileSpec(
        name="FP16 + TF32",
        dtype="fp16",
        tf32_matmul=True,
        tf32_cudnn=True,
        matmul_precision="high",
        attention="vanilla",
        vae_slicing=False,
        vae_tiling=False,
        cpu_offload="none",
    ),
    ProfileId.P2: ProfileSpec(
        name="FP16 + SDPA + VAE slicing",
        dtype="fp16",
        tf32_matmul=True,
        tf32_cudnn=True,
        matmul_precision="high",
        attention="sdpa",
        vae_slicing=True,
        vae_tiling=False,
        cpu_offload="none",
    ),
    ProfileId.P3: ProfileSpec(
        name="P2 + model CPU offload",
        dtype="fp16",
        tf32_matmul=True,
        tf32_cudnn=True,
        matmul_precision="high",
        attention="sdpa",
        vae_slicing=True,
        vae_tiling=False,
        cpu_offload="model",
    ),
}


def get_profile_spec(
    profile_id: ProfileId,
    profiles: dict[ProfileId, ProfileSpec] | None = None,
) -> ProfileSpec:
    """Resolve ProfileSpec from provided map, configs/profiles.yaml, or built-in defaults."""
    if profiles is not None and profile_id in profiles:
        return profiles[profile_id]
    yaml_path = Path("configs/profiles.yaml")
    if yaml_path.is_file():
        loaded = load_profiles(yaml_path)
        if profile_id in loaded:
            return loaded[profile_id]
    return _BUILTIN_PROFILES[profile_id]


def apply_profile(
    pipe: Any,
    profile_id: ProfileId,
    *,
    profiles: dict[ProfileId, ProfileSpec] | None = None,
    vae_tiling: bool | None = None,
) -> AppliedProfile:
    """Configure attention processor, VAE slicing/tiling, and offload hooks on a pipeline."""
    spec = get_profile_spec(profile_id, profiles)

    attn_proc = AttnProcessor2_0() if spec.attention == "sdpa" else AttnProcessor()
    unet = getattr(pipe, "unet", None)
    if unet is not None and hasattr(unet, "set_attn_processor"):
        unet.set_attn_processor(attn_proc)
    elif hasattr(pipe, "set_attn_processor"):
        pipe.set_attn_processor(attn_proc)

    if spec.vae_slicing and hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    elif not spec.vae_slicing and hasattr(pipe, "disable_vae_slicing"):
        pipe.disable_vae_slicing()

    use_tiling = spec.vae_tiling if vae_tiling is None else vae_tiling
    if use_tiling and hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    elif not use_tiling and hasattr(pipe, "disable_vae_tiling"):
        pipe.disable_vae_tiling()

    if spec.cpu_offload == "model" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    elif spec.cpu_offload == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload()

    dtype_val = spec.dtype if spec.dtype in {"fp32", "fp16", "bf16"} else "fp16"
    attn_val = "sdpa" if spec.attention == "sdpa" else "vanilla"
    offload_val = (
        spec.cpu_offload if spec.cpu_offload in {"none", "model", "sequential"} else "none"
    )
    return AppliedProfile(
        profile=profile_id,
        dtype=dtype_val,  # type: ignore[arg-type]
        tf32_matmul=spec.tf32_matmul,
        tf32_cudnn=spec.tf32_cudnn,
        attention=attn_val,  # type: ignore[arg-type]
        vae_slicing=spec.vae_slicing,
        vae_tiling=use_tiling,
        cpu_offload=offload_val,  # type: ignore[arg-type]
    )
