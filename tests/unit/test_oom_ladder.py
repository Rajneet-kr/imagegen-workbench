"""Unit tests for the 6-step OOM recovery ladder and outside-except cleanup."""

from __future__ import annotations

import sys
from datetime import UTC, datetime

from imagegen.contracts import Category, GenerationRequest, GenerationResult, ModelId, ProfileId
from imagegen.manager.oom import (
    OomContext,
    OomLadderCallbacks,
    OomLadderConfig,
    run_with_oom_ladder,
)
from tests.fixtures import FakeCuda


class _FakeOomError(RuntimeError):
    """Simulated OOM exception for CPU-only unit tests."""


class _RecordingCallbacks(OomLadderCallbacks):
    def __init__(self) -> None:
        self.actions: list[str] = []

    def enable_vae_slicing_tiling(self) -> bool:
        self.actions.append("vae_tiling")
        return True

    def enable_model_cpu_offload(self) -> bool:
        self.actions.append("model_cpu_offload")
        return True

    def enable_sequential_cpu_offload(self) -> bool:
        self.actions.append("sequential_offload")
        return True


def _req() -> GenerationRequest:
    return GenerationRequest(
        request_id="oom-test",
        category=Category.PORTRAIT,
        model_id=ModelId.SD15,
        profile=ProfileId.P0,
        prompt="a portrait",
        width=512,
        height=512,
    )


def _ok_result(req: GenerationRequest) -> GenerationResult:
    return GenerationResult(
        run_id=req.request_id,
        request=req,
        status="ok",
        degradations=[],
        applied_profile=None,
        effective_width=req.width,
        effective_height=req.height,
        effective_steps=req.steps,
        image_paths=[],
        telemetry=None,
        created_at=datetime.now(UTC),
        prompt_hash=req.prompt_hash(),
        library_versions={"torch": "fake"},
    )


def test_oom_ladder_recovers_and_cleans_up_outside_except() -> None:
    cuda = FakeCuda()
    callbacks = _RecordingCallbacks()
    attempts = 0
    exc_active_during_cleanup: list[bool] = []

    original_empty_cache = cuda.empty_cache

    def _spy_empty_cache() -> None:
        # Must NOT be inside an active exception handler when cleanup runs!
        exc_active_during_cleanup.append(sys.exc_info()[0] is not None)
        original_empty_cache()

    cuda.empty_cache = _spy_empty_cache  # type: ignore[method-assign]

    def _attempt(req: GenerationRequest, _ctx: OomContext) -> GenerationResult:
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise _FakeOomError(f"OOM on attempt {attempts}")
        return _ok_result(req)

    result = run_with_oom_ladder(
        _req(),
        _attempt,
        config=OomLadderConfig(
            callbacks=callbacks,
            cleanup_backend=cuda,
            oom_exception_types=(_FakeOomError,),
        ),
    )

    assert result.status == "degraded"
    assert result.degradations == ["oom_retry", "vae_tiling", "res_downscale:448"]
    assert result.effective_width == 448
    assert result.effective_height == 448
    assert callbacks.actions == ["vae_tiling"]
    assert exc_active_during_cleanup and all(flag is False for flag in exc_active_during_cleanup)


def test_oom_ladder_exhausted_returns_oom_failed() -> None:
    cuda = FakeCuda()
    callbacks = _RecordingCallbacks()

    def _always_oom(_req: GenerationRequest, _ctx: OomContext) -> GenerationResult:
        raise _FakeOomError("persistent OOM")

    result = run_with_oom_ladder(
        _req(),
        _always_oom,
        config=OomLadderConfig(
            callbacks=callbacks,
            cleanup_backend=cuda,
            oom_exception_types=(_FakeOomError,),
        ),
    )

    assert result.status == "oom_failed"
    assert result.degradations == [
        "oom_retry",
        "vae_tiling",
        "res_downscale:448",
        "res_downscale:384",
        "model_cpu_offload",
        "sequential_offload",
        "oom_failed",
    ]
    assert result.error == "persistent OOM"
    assert callbacks.actions == ["vae_tiling", "model_cpu_offload", "sequential_offload"]
