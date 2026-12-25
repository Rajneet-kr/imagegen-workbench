"""Unified telemetry context manager producing TelemetrySnapshot contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from types import TracebackType
from typing import Literal

import torch

from imagegen.contracts import TelemetrySnapshot
from imagegen.telemetry.cuda_timer import CudaTimer
from imagegen.telemetry.memory import MemoryTracker
from imagegen.telemetry.nvml_sampler import NvmlSampler

MS_PER_SECOND = 1000.0


class TelemetryCollector:
    """Wraps a GPU stage with CudaTimer, MemoryTracker, and NvmlSampler."""

    def __init__(
        self,
        stage: Literal["load", "generate", "decode", "evict", "idle"],
        *,
        num_steps: int | None = None,
        timer: CudaTimer | None = None,
        sampler: NvmlSampler | None = None,
        memory_tracker: MemoryTracker | None = None,
    ) -> None:
        self._stage = stage
        self._num_steps = num_steps
        self._timer = timer if timer is not None else CudaTimer()
        self._sampler = sampler if sampler is not None else NvmlSampler()
        self._memory = memory_tracker if memory_tracker is not None else MemoryTracker()
        self.snapshot: TelemetrySnapshot | None = None

    def __enter__(self) -> TelemetryCollector:
        self._memory.reset_peak()
        self._sampler.start()
        self._timer.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._timer.stop()
        nvml = self._sampler.stop()
        peak = self._memory.read_peak()

        latency_ms = round(self._timer.cuda_ms, 3) if self._timer.cuda_ms is not None else None
        wall_ms = round(self._timer.wall_ms, 3)
        denom_ms = latency_ms if latency_ms is not None else wall_ms
        it_per_s: float | None = None
        if self._num_steps is not None and self._num_steps > 0 and denom_ms > 0:
            it_per_s = round(self._num_steps / (denom_ms / MS_PER_SECOND), 3)

        gpu_name = nvml.gpu_name
        if gpu_name == "unknown" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)

        self.snapshot = TelemetrySnapshot(
            stage=self._stage,
            latency_ms=latency_ms,
            wall_ms=wall_ms,
            it_per_s=it_per_s,
            torch_alloc_peak_mib=peak.alloc_peak_mib,
            torch_reserved_peak_mib=peak.reserved_peak_mib,
            nvml_used_peak_mib=nvml.used_peak_mib,
            nvml_used_baseline_mib=nvml.used_baseline_mib,
            nvml_vram_delta_mib=nvml.vram_delta_mib,
            gpu_util_mean_pct=nvml.gpu_util_mean_pct,
            gpu_util_max_pct=nvml.gpu_util_max_pct,
            sm_clock_mhz_mean=nvml.sm_clock_mhz_mean,
            temp_c_max=nvml.temp_c_max,
            power_w_mean=nvml.power_w_mean,
            throttle_suspected=nvml.throttle_suspected,
            torch_version=torch.__version__,
            cuda_version=str(torch.version.cuda or "cpu"),
            driver_version=nvml.driver_version,
            gpu_name=gpu_name,
            sampled_at=datetime.now(UTC),
        )
