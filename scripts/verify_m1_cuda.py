"""Milestone 1 CUDA verification script: ModelManager load -> TelemetryCollector -> evict."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any

import torch
from torch import nn

from imagegen.contracts import (
    AppliedProfile,
    GenerationRequest,
    GenerationResult,
    ManagerState,
    ModelId,
    ProfileId,
)
from imagegen.manager import ModelManager
from imagegen.optimization.precision import precision_scope
from imagegen.telemetry import TelemetryCollector

MATRIX_DIM = 4096
SYNTHETIC_STEPS = 5


class _DummyCudaEngine:
    """Minimal ImageEngine wrapping a dummy CUDA nn.Module (~64 MiB)."""

    def __init__(self, profile: ProfileId) -> None:
        self.model_id = ModelId.SD15
        self.offload_active = False
        self.applied_profile = AppliedProfile(
            profile=profile,
            dtype="fp16",
            tf32_matmul=True,
            tf32_cudnn=True,
            attention="sdpa",
            vae_slicing=True,
            vae_tiling=False,
            cpu_offload="none",
        )
        self.module: nn.Module | None = nn.Linear(MATRIX_DIM, MATRIX_DIM, bias=False).to(
            device="cuda", dtype=torch.float32
        )
        self._last_tensor: torch.Tensor | None = None

    def generate(
        self,
        request: GenerationRequest,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        if self.module is None:
            raise RuntimeError("Engine already unloaded")
        x = torch.randn(32, MATRIX_DIM, device="cuda", dtype=torch.float32)
        with torch.no_grad(), precision_scope(self.applied_profile):
            for _ in range(SYNTHETIC_STEPS):
                x = self.module(x)
        self._last_tensor = x
        return GenerationResult(
            run_id=request.request_id,
            request=request,
            status="ok",
            degradations=[],
            applied_profile=self.applied_profile,
            effective_width=request.width,
            effective_height=request.height,
            effective_steps=SYNTHETIC_STEPS,
            image_paths=[],
            telemetry=None,
            proxies={},
            created_at=datetime.now(UTC),
            prompt_hash=request.prompt_hash(),
            library_versions={"torch": torch.__version__},
        )

    def unload(self) -> None:
        self._last_tensor = None
        self.module = None

    def torch_modules(self) -> Iterable[Any]:
        return [self.module] if self.module is not None else []


def _prime_cublas_workspace() -> None:
    """Trigger PyTorch's one-time 8.125 MiB cuBLAS workspace allocation before baseline."""
    a = torch.empty((16, 16), device="cuda", dtype=torch.float32)
    _ = a @ a
    del a
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def main() -> int:
    """Verify CUDA load, synthetic telemetry capture, and full VRAM eviction."""
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available.")
        return 1

    _prime_cublas_workspace()
    baseline_alloc = torch.cuda.memory_allocated()
    manager = ModelManager(loaders={ModelId.SD15: _DummyCudaEngine})

    print(f"Baseline torch.cuda.memory_allocated(): {baseline_alloc} bytes")

    with manager.lease(ModelId.SD15, ProfileId.P2) as engine:
        loaded_alloc = torch.cuda.memory_allocated()
        print(f"After load torch.cuda.memory_allocated(): {loaded_alloc / (1024 * 1024):.2f} MiB")

        with TelemetryCollector(stage="generate", num_steps=SYNTHETIC_STEPS) as tc:
            req = GenerationRequest(
                request_id="m1-verify",
                category="architecture",
                model_id=ModelId.SD15,
                profile=ProfileId.P2,
            )
            engine.generate(req)

        snap = tc.snapshot
        assert snap is not None  # noqa: S101
        print(
            f"TelemetrySnapshot: stage={snap.stage}, gpu={snap.gpu_name}, "
            f"cuda_ms={snap.latency_ms}, wall_ms={snap.wall_ms}, it/s={snap.it_per_s}, "
            f"torch_alloc_peak={snap.torch_alloc_peak_mib:.2f} MiB, "
            f"nvml_delta={snap.nvml_vram_delta_mib:.2f} MiB"
        )

    evict_snap = manager.evict()
    post_evict_alloc = torch.cuda.memory_allocated()
    status = manager.status()

    print(f"Post-evict torch.cuda.memory_allocated(): {post_evict_alloc} bytes")
    print(
        f"Manager state: {status.state.value}, "
        f"evict_stage={evict_snap.stage if evict_snap else None}"
    )

    if post_evict_alloc != baseline_alloc or status.state != ManagerState.UNLOADED:
        print("ERROR: VRAM did not return cleanly to baseline!")
        return 1

    print("PASS: Dummy CUDA module loaded, timed, and evicted cleanly to baseline VRAM.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
