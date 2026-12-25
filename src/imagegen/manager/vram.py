"""CUDA cleanup helpers and pre-load VRAM budget checks."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Protocol

import torch


class CudaCleanupBackend(Protocol):
    """Protocol for CUDA cleanup and memory inspection (supports test fakes)."""

    def is_available(self) -> bool: ...

    def synchronize(self) -> None: ...

    def empty_cache(self) -> None: ...

    def ipc_collect(self) -> None: ...

    def memory_allocated(self) -> int: ...

    def memory_reserved(self) -> int: ...


class TorchCudaCleanupBackend:
    """Real torch.cuda cleanup backend."""

    def is_available(self) -> bool:
        return torch.cuda.is_available()

    def synchronize(self) -> None:
        torch.cuda.synchronize()

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    def ipc_collect(self) -> None:
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()

    def memory_allocated(self) -> int:
        return int(torch.cuda.memory_allocated())

    def memory_reserved(self) -> int:
        return int(torch.cuda.memory_reserved())


@dataclass(frozen=True)
class BudgetCheckResult:
    """Outcome of a pre-load or pre-step VRAM budget verification."""

    allowed: bool
    estimated_mib: float
    free_mib: float
    safety_margin_mib: float
    available_mib: float
    reason: str | None = None


def cleanup_cuda(backend: CudaCleanupBackend | None = None) -> None:
    """Run gc.collect() followed by CUDA synchronize, empty_cache, and ipc_collect."""
    be = backend if backend is not None else TorchCudaCleanupBackend()
    gc.collect()
    if be.is_available():
        be.synchronize()
        be.empty_cache()
        be.ipc_collect()


def budget_check(
    estimated_mib: float,
    free_mib: float,
    safety_margin_mib: float = 512.0,
) -> BudgetCheckResult:
    """Check whether estimated_mib fits inside free_mib minus safety_margin_mib."""
    available_mib = max(0.0, free_mib - safety_margin_mib)
    if estimated_mib > available_mib:
        reason = (
            f"Estimated VRAM {estimated_mib:.1f} MiB exceeds available "
            f"{available_mib:.1f} MiB (free={free_mib:.1f} MiB, margin={safety_margin_mib:.1f} MiB)"
        )
        return BudgetCheckResult(
            allowed=False,
            estimated_mib=estimated_mib,
            free_mib=free_mib,
            safety_margin_mib=safety_margin_mib,
            available_mib=available_mib,
            reason=reason,
        )
    return BudgetCheckResult(
        allowed=True,
        estimated_mib=estimated_mib,
        free_mib=free_mib,
        safety_margin_mib=safety_margin_mib,
        available_mib=available_mib,
        reason=None,
    )
