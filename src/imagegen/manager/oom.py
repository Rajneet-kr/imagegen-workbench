"""Structured OOM recovery ladder (SDD Section 3.5).

CRITICAL: Never retry inside an `except OutOfMemoryError` block. Capture the error
message, exit the `except` block so frame locals/tensors are released, then run
CUDA cleanup before applying the next degradation step.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import torch

from imagegen.contracts import AppliedProfile, GenerationRequest, GenerationResult, ModelId
from imagegen.manager.vram import CudaCleanupBackend, budget_check, cleanup_cuda

DOWNSCALE_LADDER = (448, 384)
DEFAULT_SAFETY_MARGIN_MIB = 512.0


@dataclass
class OomContext:
    """Mutable degradation state tracked across OOM recovery ladder attempts."""

    request: GenerationRequest
    applied_profile: AppliedProfile | None = None
    degradations: list[str] = field(default_factory=list)
    vram_slicing_enabled: bool = False
    vram_tiling_enabled: bool = False
    cpu_offload_mode: str = "none"


class OomLadderCallbacks:
    """Hooks invoked by the OOM ladder to reconfigure a resident engine/pipeline."""

    def enable_vae_slicing_tiling(self) -> bool:
        """Enable VAE slicing and tiling; return True if applicable and applied."""
        return False

    def enable_model_cpu_offload(self) -> bool:
        """Enable model CPU offload; return True if applicable and applied."""
        return False

    def enable_sequential_cpu_offload(self) -> bool:
        """Enable sequential CPU offload; return True if applicable and applied."""
        return False


@dataclass(frozen=True)
class OomLadderConfig:
    """Optional configuration and injected dependencies for run_with_oom_ladder."""

    callbacks: OomLadderCallbacks | None = None
    cleanup_backend: CudaCleanupBackend | None = None
    free_mib_fn: Callable[[], float] | None = None
    estimated_mib: float = 0.0
    safety_margin_mib: float = DEFAULT_SAFETY_MARGIN_MIB
    oom_exception_types: tuple[type[BaseException], ...] = (torch.cuda.OutOfMemoryError,)
    library_versions: dict[str, str] | None = None


def _build_recovery_steps(
    request: GenerationRequest,
    cb: OomLadderCallbacks,
) -> list[tuple[str, Callable[[OomContext], bool]]]:
    is_diffusion = request.model_id in {ModelId.SD15, ModelId.SDXL_TURBO}
    is_vae_or_diffusion = is_diffusion or request.model_id in {
        ModelId.VAE_SD15,
        ModelId.VAE_SDXL_FIX,
    }

    def _retry(_ctx: OomContext) -> bool:
        return True

    def _vae_tiling(ctx: OomContext) -> bool:
        if is_vae_or_diffusion and cb.enable_vae_slicing_tiling():
            ctx.vram_slicing_enabled = True
            ctx.vram_tiling_enabled = True
            return True
        return False

    def _make_downscale(target_res: int) -> Callable[[OomContext], bool]:
        def _downscale(ctx: OomContext) -> bool:
            if ctx.request.width <= target_res and ctx.request.height <= target_res:
                return False
            ctx.request = ctx.request.model_copy(
                update={
                    "width": min(ctx.request.width, target_res),
                    "height": min(ctx.request.height, target_res),
                }
            )
            return True

        return _downscale

    def _model_offload(ctx: OomContext) -> bool:
        if request.model_id == ModelId.SD15 and cb.enable_model_cpu_offload():
            ctx.cpu_offload_mode = "model"
            return True
        return False

    def _seq_offload(ctx: OomContext) -> bool:
        if is_diffusion and cb.enable_sequential_cpu_offload():
            ctx.cpu_offload_mode = "sequential"
            return True
        return False

    steps: list[tuple[str, Callable[[OomContext], bool]]] = [
        ("oom_retry", _retry),
        ("vae_tiling", _vae_tiling),
    ]
    if is_diffusion:
        for res in DOWNSCALE_LADDER:
            steps.append((f"res_downscale:{res}", _make_downscale(res)))
    steps.append(("model_cpu_offload", _model_offload))
    steps.append(("sequential_offload", _seq_offload))
    return steps


def _try_attempt(
    attempt_fn: Callable[[GenerationRequest, OomContext], GenerationResult],
    ctx: OomContext,
    oom_types: tuple[type[BaseException], ...],
) -> tuple[GenerationResult | None, str | None]:
    try:
        return attempt_fn(ctx.request, ctx), None
    except oom_types as exc:
        return None, str(exc) or "CUDA out of memory"


def run_with_oom_ladder(
    request: GenerationRequest,
    attempt_fn: Callable[[GenerationRequest, OomContext], GenerationResult],
    *,
    config: OomLadderConfig | None = None,
) -> GenerationResult:
    """Execute attempt_fn with the 6-step OOM recovery ladder."""
    cfg = config if config is not None else OomLadderConfig()
    cb = cfg.callbacks if cfg.callbacks is not None else OomLadderCallbacks()
    versions = (
        cfg.library_versions if cfg.library_versions is not None else {"torch": torch.__version__}
    )
    ctx = OomContext(request=request)

    result, last_oom = _try_attempt(attempt_fn, ctx, cfg.oom_exception_types)
    if result is not None:
        return result

    for tag, prepare in _build_recovery_steps(request, cb):
        if not prepare(ctx):
            continue
        cleanup_cuda(cfg.cleanup_backend)
        if cfg.free_mib_fn is not None and cfg.estimated_mib > 0:
            budget_check(cfg.estimated_mib, cfg.free_mib_fn(), cfg.safety_margin_mib)
        ctx.degradations.append(tag)
        result, oom_err = _try_attempt(attempt_fn, ctx, cfg.oom_exception_types)
        if result is not None:
            return _mark_degraded(result, ctx.degradations)
        last_oom = oom_err

    cleanup_cuda(cfg.cleanup_backend)
    ctx.degradations.append("oom_failed")
    return GenerationResult(
        run_id=request.request_id,
        request=ctx.request,
        status="oom_failed",
        degradations=list(ctx.degradations),
        applied_profile=ctx.applied_profile,
        effective_width=ctx.request.width,
        effective_height=ctx.request.height,
        effective_steps=ctx.request.steps,
        image_paths=[],
        telemetry=None,
        proxies={},
        error=last_oom or "CUDA out of memory after recovery ladder",
        created_at=datetime.now(UTC),
        prompt_hash=ctx.request.prompt_hash(),
        library_versions=versions,
    )


def _mark_degraded(result: GenerationResult, degradations: list[str]) -> GenerationResult:
    merged: list[str] = list(result.degradations)
    for item in degradations:
        if item not in merged:
            merged.append(item)
    return result.model_copy(update={"status": "degraded", "degradations": merged})


def build_pipeline_oom_callbacks(pipe: Any) -> OomLadderCallbacks:
    """Create OomLadderCallbacks bound to a Diffusers pipeline or engine object."""

    class _PipeCallbacks(OomLadderCallbacks):
        def enable_vae_slicing_tiling(self) -> bool:
            applied = False
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
                applied = True
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
                applied = True
            return applied

        def enable_model_cpu_offload(self) -> bool:
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                return True
            return False

        def enable_sequential_cpu_offload(self) -> bool:
            if hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
                return True
            return False

    return _PipeCallbacks()
