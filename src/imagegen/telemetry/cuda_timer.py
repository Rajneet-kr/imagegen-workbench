"""GPU event timer with CPU perf_counter fallback when CUDA is unavailable."""

from __future__ import annotations

import time
from types import TracebackType
from typing import Any

import torch

MS_PER_SECOND = 1000.0


class CudaTimer:
    """Measures GPU kernel elapsed time via cuda.Event and wall time via perf_counter."""

    def __init__(self, *, use_cuda: bool | None = None) -> None:
        self._use_cuda = torch.cuda.is_available() if use_cuda is None else use_cuda
        self._wall_start: float | None = None
        self._start_event: Any = None
        self._end_event: Any = None
        self.wall_ms: float = 0.0
        self.cuda_ms: float | None = None

    @property
    def elapsed_ms(self) -> float:
        """Return CUDA event elapsed ms when available, otherwise wall-clock ms."""
        return self.cuda_ms if self.cuda_ms is not None else self.wall_ms

    def start(self) -> None:
        """Start wall-clock and optional CUDA event timing."""
        self.wall_ms = 0.0
        self.cuda_ms = None
        if self._use_cuda:
            torch.cuda.synchronize()
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        self._wall_start = time.perf_counter()

    def stop(self) -> float:
        """Stop timing, synchronize CUDA, and return elapsed_ms."""
        if self._wall_start is None:
            raise RuntimeError("CudaTimer.stop() called before start()")

        if self._use_cuda and self._start_event is not None and self._end_event is not None:
            self._end_event.record()
            torch.cuda.synchronize()
            self.cuda_ms = float(self._start_event.elapsed_time(self._end_event))

        self.wall_ms = (time.perf_counter() - self._wall_start) * MS_PER_SECOND
        self._wall_start = None
        return self.elapsed_ms

    def __enter__(self) -> CudaTimer:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._wall_start is not None:
            self.stop()
