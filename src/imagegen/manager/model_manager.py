"""Single-residency GPU ModelManager state machine, lease API, and 9-step eviction."""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from imagegen.contracts import (
    ManagerState,
    ManagerStatus,
    ModelId,
    ProfileId,
    TelemetrySnapshot,
)
from imagegen.engines.base import ImageEngine
from imagegen.logging_setup import get_logger
from imagegen.manager.vram import (
    BudgetCheckResult,
    CudaCleanupBackend,
    TorchCudaCleanupBackend,
    budget_check,
    cleanup_cuda,
)
from imagegen.telemetry.collector import TelemetryCollector
from imagegen.telemetry.memory import CudaMemoryBackend, MemoryTracker, TorchCudaMemoryBackend
from imagegen.telemetry.nvml_sampler import NvmlBackend, NvmlSampler

DEFAULT_SAFETY_MARGIN_MIB = 512.0
DEFAULT_LEAK_TOLERANCE_MIB = 150.0
DEFAULT_FALLBACK_VRAM_ESTIMATES_MIB: dict[ModelId, float] = {
    ModelId.VAE_SD15: 1700.0,
    ModelId.VAE_SDXL_FIX: 1800.0,
    ModelId.BIGGAN_DEEP_256: 1000.0,
    ModelId.SD15: 3500.0,
    ModelId.SDXL_TURBO: 6400.0,
}


class InsufficientVramError(RuntimeError):
    """Raised before loading when estimated VRAM exceeds free minus safety margin."""


class CancelledByManager(RuntimeError):
    """Raised cooperatively between steps when ModelManager cancels an active run."""


LoaderFactory = Callable[[ProfileId], ImageEngine]


@dataclass(frozen=True)
class ManagerBackends:
    """Injectable telemetry/CUDA backends for ModelManager (supports test fakes)."""

    nvml: NvmlBackend | None = None
    cuda_cleanup: CudaCleanupBackend | None = None
    cuda_memory: CudaMemoryBackend | None = None


class ModelManager:
    """Thread-safe single-residency GPU lifecycle manager for ImageEngine instances."""

    def __init__(
        self,
        loaders: dict[ModelId, LoaderFactory],
        *,
        vram_estimates: dict[tuple[ModelId, ProfileId], float] | None = None,
        safety_margin_mib: float = DEFAULT_SAFETY_MARGIN_MIB,
        leak_tolerance_mib: float = DEFAULT_LEAK_TOLERANCE_MIB,
        backends: ManagerBackends | None = None,
    ) -> None:
        self._loaders = dict(loaders)
        self._vram_estimates = dict(vram_estimates or {})
        self._safety_margin_mib = safety_margin_mib
        self._leak_tolerance_mib = leak_tolerance_mib

        be = backends if backends is not None else ManagerBackends()
        self._cleanup_backend: CudaCleanupBackend = (
            be.cuda_cleanup if be.cuda_cleanup is not None else TorchCudaCleanupBackend()
        )
        self._memory_backend: CudaMemoryBackend = (
            be.cuda_memory if be.cuda_memory is not None else TorchCudaMemoryBackend()
        )
        self._memory_tracker = MemoryTracker(backend=self._memory_backend)
        self._nvml_sampler = NvmlSampler(backend=be.nvml)

        self._lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._state: ManagerState = ManagerState.UNLOADED
        self._engine: ImageEngine | None = None
        self._model_id: ModelId | None = None
        self._profile: ProfileId | None = None
        self._error: str | None = None
        self._pre_load_alloc_mib: float = 0.0
        self._last_eviction_snapshot: TelemetrySnapshot | None = None
        self._log = get_logger(__name__)

    def estimate_vram_mib(self, model_id: ModelId, profile: ProfileId) -> float:
        """Return estimated VRAM in MiB for (model_id, profile)."""
        if (model_id, profile) in self._vram_estimates:
            return self._vram_estimates[(model_id, profile)]
        return DEFAULT_FALLBACK_VRAM_ESTIMATES_MIB[model_id]

    def budget_check(self, model_id: ModelId, profile: ProfileId) -> BudgetCheckResult:
        """Check current NVML free VRAM against model/profile estimate minus margin."""
        est_mib = self.estimate_vram_mib(model_id, profile)
        sample = self._nvml_sampler.current_sample()
        if sample is None:
            return BudgetCheckResult(
                allowed=True,
                estimated_mib=est_mib,
                free_mib=0.0,
                safety_margin_mib=self._safety_margin_mib,
                available_mib=0.0,
                reason=None,
            )
        return budget_check(est_mib, sample.free_mib, self._safety_margin_mib)

    def cancel_active(self) -> None:
        """Signal cooperative cancellation to the currently leased engine."""
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        """Check whether cooperative cancellation was requested."""
        return self._cancel_event.is_set()

    def _make_collector(self, stage: str) -> TelemetryCollector:
        return TelemetryCollector(
            stage=stage,  # type: ignore[arg-type]
            sampler=self._nvml_sampler,
            memory_tracker=self._memory_tracker,
        )

    def _load_locked(self, model_id: ModelId, profile: ProfileId) -> ImageEngine:
        if model_id not in self._loaders:
            raise KeyError(f"No loader registered for model {model_id.value!r}")

        check = self.budget_check(model_id, profile)
        if not check.allowed:
            raise InsufficientVramError(check.reason or "Insufficient VRAM for model load")

        self._state = ManagerState.LOADING
        self._error = None
        pre_alloc, _ = self._memory_tracker.current_mib()
        self._pre_load_alloc_mib = pre_alloc
        self._log.info(
            "model_loading",
            model_id=model_id.value,
            profile=profile.value,
            pre_load_alloc_mib=pre_alloc,
            free_mib=check.free_mib,
        )

        try:
            engine = self._loaders[model_id](profile)
        except Exception as exc:
            self._engine = None
            self._model_id = None
            self._profile = None
            self._state = ManagerState.ERROR
            self._error = f"load_failed: {type(exc).__name__}: {exc}"
            self._log.error("model_load_failed", model_id=model_id.value, error=self._error)
            raise

        self._engine = engine
        self._model_id = model_id
        self._profile = profile
        self._state = ManagerState.READY
        return engine

    @contextmanager
    def lease(self, model_id: ModelId, profile: ProfileId) -> Iterator[ImageEngine]:
        """Acquire exclusive GPU access for (model_id, profile), swapping if needed."""
        with self._lock:
            self._cancel_event.clear()
            if self._engine is not None and (
                self._model_id != model_id or self._profile != profile
            ):
                self.evict()

            if self._engine is None:
                self._load_locked(model_id, profile)

            if self._engine is None:
                raise RuntimeError("ModelManager failed to load engine")

            self._state = ManagerState.BUSY
            try:
                yield self._engine
            finally:
                if self._state == ManagerState.BUSY:
                    self._state = ManagerState.READY

    def evict(self) -> TelemetrySnapshot | None:
        """Execute the 9-step eviction protocol and verify VRAM returns to baseline."""
        with self._lock:
            if self._engine is None and self._state == ManagerState.UNLOADED:
                return None

            # Step 1: Mark EVICTING
            self._state = ManagerState.EVICTING
            engine = self._engine

            with self._make_collector("evict") as tc:
                if engine is not None:
                    _release_engine(engine)

                # Step 5: Drop local & manager references
                self._engine = None
                del engine

                # Steps 6 & 7: gc.collect + CUDA sync/empty_cache/ipc_collect
                cleanup_cuda(self._cleanup_backend)

                # Step 8: Verify allocated memory returned within leak_tolerance_mib
                post_alloc_mib, _ = self._memory_tracker.current_mib()
                leaked_mib = post_alloc_mib - self._pre_load_alloc_mib
                if leaked_mib > self._leak_tolerance_mib:
                    cleanup_cuda(self._cleanup_backend)
                    post_alloc_mib, _ = self._memory_tracker.current_mib()
                    leaked_mib = post_alloc_mib - self._pre_load_alloc_mib

            snapshot = tc.snapshot
            self._last_eviction_snapshot = snapshot

            if leaked_mib > self._leak_tolerance_mib:
                self._state = ManagerState.ERROR
                self._error = (
                    f"leak_suspected: allocated {post_alloc_mib:.1f} MiB vs baseline "
                    f"{self._pre_load_alloc_mib:.1f} MiB (delta {leaked_mib:.1f} MiB > "
                    f"{self._leak_tolerance_mib:.1f} MiB). Restart workbench recommended."
                )
                self._log.warning(
                    "vram_leak_suspected",
                    post_alloc_mib=post_alloc_mib,
                    baseline_mib=self._pre_load_alloc_mib,
                    delta_mib=leaked_mib,
                )
            else:
                # Step 9: UNLOADED
                self._model_id = None
                self._profile = None
                self._error = None
                self._state = ManagerState.UNLOADED
                self._log.info(
                    "model_evicted",
                    post_alloc_mib=post_alloc_mib,
                    baseline_mib=self._pre_load_alloc_mib,
                )

            return snapshot

    @property
    def last_eviction_snapshot(self) -> TelemetrySnapshot | None:
        """Return the most recent eviction TelemetrySnapshot."""
        return self._last_eviction_snapshot

    def status(self) -> ManagerStatus:
        """Return live state, resident model/profile, torch alloc/reserved, and NVML metrics."""
        with self._lock:
            alloc_mib, reserved_mib = self._memory_tracker.current_mib()
            sample = self._nvml_sampler.current_sample()
            return ManagerStatus(
                state=self._state,
                model_id=self._model_id,
                profile=self._profile,
                torch_alloc_mib=alloc_mib,
                torch_reserved_mib=reserved_mib,
                nvml_used_mib=round(sample.used_mib, 2) if sample is not None else None,
                nvml_free_mib=round(sample.free_mib, 2) if sample is not None else None,
                nvml_total_mib=round(sample.total_mib, 2) if sample is not None else None,
                gpu_util_pct=sample.gpu_util_pct if sample is not None else None,
                temp_c=sample.temp_c if sample is not None else None,
                error=self._error,
            )


def _release_engine(engine: ImageEngine) -> None:
    """Run steps 2-4 in a dedicated frame so local module refs exit before cleanup."""
    modules = list(engine.torch_modules())
    offload_active = bool(getattr(engine, "offload_active", False))
    if offload_active:
        for mod in modules:
            if hasattr(mod, "maybe_free_model_hooks"):
                mod.maybe_free_model_hooks()
    else:
        for mod in modules:
            _move_module_to_cpu(mod)
    engine.unload()


def _move_module_to_cpu(mod: Any) -> None:
    """Move an nn.Module or Diffusers pipeline's subcomponents to CPU safely."""
    if isinstance(mod, torch.nn.Module):
        mod.to("cpu")
        gc.collect()
        return

    subcomponent_names = ("unet", "text_encoder", "text_encoder_2", "vae", "generator")
    moved_sub = False
    for attr in subcomponent_names:
        sub = getattr(mod, attr, None)
        if sub is not None and hasattr(sub, "to"):
            sub.to("cpu")
            moved_sub = True
    if not moved_sub and hasattr(mod, "to"):
        mod.to("cpu")
    gc.collect()
