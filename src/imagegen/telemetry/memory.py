"""PyTorch CUDA allocator peak memory tracking with injectable backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

MIB = 1024.0 * 1024.0


class CudaMemoryBackend(Protocol):
    """Protocol for torch.cuda memory stats (supports unit test fakes)."""

    def is_available(self) -> bool: ...

    def reset_peak_memory_stats(self) -> None: ...

    def memory_allocated(self) -> int: ...

    def memory_reserved(self) -> int: ...

    def max_memory_allocated(self) -> int: ...

    def max_memory_reserved(self) -> int: ...


class TorchCudaMemoryBackend:
    """Real torch.cuda allocator backend."""

    def is_available(self) -> bool:
        return torch.cuda.is_available()

    def reset_peak_memory_stats(self) -> None:
        torch.cuda.reset_peak_memory_stats()

    def memory_allocated(self) -> int:
        return int(torch.cuda.memory_allocated())

    def memory_reserved(self) -> int:
        return int(torch.cuda.memory_reserved())

    def max_memory_allocated(self) -> int:
        return int(torch.cuda.max_memory_allocated())

    def max_memory_reserved(self) -> int:
        return int(torch.cuda.max_memory_reserved())


@dataclass(frozen=True)
class PeakMemoryStats:
    """Peak PyTorch allocator measurements in MiB."""

    alloc_peak_mib: float
    reserved_peak_mib: float


class MemoryTracker:
    """Tracks PyTorch CUDA allocator current and peak MiB."""

    def __init__(self, backend: CudaMemoryBackend | None = None) -> None:
        self._backend: CudaMemoryBackend = (
            backend if backend is not None else TorchCudaMemoryBackend()
        )

    def reset_peak(self) -> None:
        """Reset CUDA peak memory counters if CUDA is available."""
        if self._backend.is_available():
            self._backend.reset_peak_memory_stats()

    def current_mib(self) -> tuple[float, float]:
        """Return (allocated_mib, reserved_mib)."""
        if not self._backend.is_available():
            return (0.0, 0.0)
        return (
            round(self._backend.memory_allocated() / MIB, 2),
            round(self._backend.memory_reserved() / MIB, 2),
        )

    def read_peak(self) -> PeakMemoryStats:
        """Return (alloc_peak_mib, reserved_peak_mib)."""
        if not self._backend.is_available():
            return PeakMemoryStats(alloc_peak_mib=0.0, reserved_peak_mib=0.0)
        return PeakMemoryStats(
            alloc_peak_mib=round(self._backend.max_memory_allocated() / MIB, 2),
            reserved_peak_mib=round(self._backend.max_memory_reserved() / MIB, 2),
        )
