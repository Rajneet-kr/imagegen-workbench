"""Device-level NVML background sampler (50 ms) safe under Windows WDDM."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from statistics import mean
from typing import Protocol

import pynvml

MIB = 1024.0 * 1024.0
MW_PER_W = 1000.0
MS_PER_S = 1000.0
PERCENT_SCALE = 100.0
DEFAULT_INTERVAL_MS = 50
DEFAULT_CLOCK_DROP_PCT = 15.0
DEFAULT_TEMP_C = 85.0
MIN_CLOCK_SAMPLES = 2


@dataclass(frozen=True)
class NvmlSample:
    """Single device-level NVML sample (never per-process under WDDM)."""

    used_mib: float
    free_mib: float
    total_mib: float
    gpu_util_pct: float | None = None
    sm_clock_mhz: float | None = None
    temp_c: float | None = None
    power_w: float | None = None


@dataclass(frozen=True)
class NvmlSummary:
    """Aggregated device-level NVML summary over a sampled interval."""

    driver_version: str
    gpu_name: str
    used_baseline_mib: float
    used_peak_mib: float
    vram_delta_mib: float
    free_min_mib: float
    total_mib: float
    gpu_util_mean_pct: float | None
    gpu_util_max_pct: float | None
    sm_clock_mhz_mean: float | None
    temp_c_max: float | None
    power_w_mean: float | None
    throttle_suspected: bool
    sample_count: int


class NvmlBackend(Protocol):
    """Injectable NVML backend protocol for real pynvml or test fakes."""

    def driver_version(self) -> str: ...

    def gpu_name(self, device_index: int = 0) -> str: ...

    def sample(self, device_index: int = 0) -> NvmlSample: ...


def _decode_str(value: str | bytes) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


class PynvmlBackend:
    """Real device-level pynvml backend."""

    def __init__(self) -> None:
        self._initialized = False

    def _ensure_init(self) -> None:
        if not self._initialized:
            pynvml.nvmlInit()
            self._initialized = True

    def close(self) -> None:
        """Shut down NVML handle if initialized."""
        if self._initialized:
            pynvml.nvmlShutdown()
            self._initialized = False

    def driver_version(self) -> str:
        self._ensure_init()
        return _decode_str(pynvml.nvmlSystemGetDriverVersion())

    def gpu_name(self, device_index: int = 0) -> str:
        self._ensure_init()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        return _decode_str(pynvml.nvmlDeviceGetName(handle))

    def sample(self, device_index: int = 0) -> NvmlSample:
        self._ensure_init()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)

        gpu_util: float | None = None
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = float(util.gpu)
        except pynvml.NVMLError:
            gpu_util = None

        sm_clock: float | None = None
        try:
            sm_clock = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
        except pynvml.NVMLError:
            sm_clock = None

        temp_c: float | None = None
        try:
            temp_c = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        except pynvml.NVMLError:
            temp_c = None

        power_w: float | None = None
        try:
            power_w = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / MW_PER_W
        except pynvml.NVMLError:
            power_w = None

        return NvmlSample(
            used_mib=float(mem.used) / MIB,
            free_mib=float(mem.free) / MIB,
            total_mib=float(mem.total) / MIB,
            gpu_util_pct=gpu_util,
            sm_clock_mhz=sm_clock,
            temp_c=temp_c,
            power_w=power_w,
        )


class NvmlSampler:
    """Polls device-level NVML metrics at 50 ms intervals on a background thread."""

    def __init__(
        self,
        backend: NvmlBackend | None = None,
        *,
        device_index: int = 0,
        interval_ms: int = DEFAULT_INTERVAL_MS,
        throttle_clock_drop_pct: float = DEFAULT_CLOCK_DROP_PCT,
        throttle_temp_c: float = DEFAULT_TEMP_C,
    ) -> None:
        self._backend: NvmlBackend = backend if backend is not None else PynvmlBackend()
        self._device_index = device_index
        self._interval_s = interval_ms / MS_PER_S
        self._throttle_clock_drop_pct = throttle_clock_drop_pct
        self._throttle_temp_c = throttle_temp_c

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._samples: list[NvmlSample] = []
        self._baseline: NvmlSample | None = None

    def current_sample(self) -> NvmlSample | None:
        """Take a single synchronous device sample, returning None if NVML is unavailable."""
        try:
            return self._backend.sample(self._device_index)
        except pynvml.NVMLError:
            return None

    def driver_and_gpu(self) -> tuple[str, str]:
        """Return (driver_version, gpu_name) safely."""
        try:
            return (
                self._backend.driver_version(),
                self._backend.gpu_name(self._device_index),
            )
        except pynvml.NVMLError:
            return ("unknown", "unknown")

    def start(self) -> None:
        """Record baseline sample and start background polling thread."""
        self._stop_event.clear()
        with self._lock:
            self._samples = []
        baseline = self.current_sample()
        self._baseline = baseline
        if baseline is not None:
            with self._lock:
                self._samples.append(baseline)

        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            sample = self.current_sample()
            if sample is not None:
                with self._lock:
                    self._samples.append(sample)

    def stop(self) -> NvmlSummary:
        """Stop background polling and compute summary statistics."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        final_sample = self.current_sample()
        with self._lock:
            if final_sample is not None:
                self._samples.append(final_sample)
            samples = list(self._samples)

        driver, gpu_name = self.driver_and_gpu()
        if not samples:
            return NvmlSummary(
                driver_version=driver,
                gpu_name=gpu_name,
                used_baseline_mib=0.0,
                used_peak_mib=0.0,
                vram_delta_mib=0.0,
                free_min_mib=0.0,
                total_mib=0.0,
                gpu_util_mean_pct=None,
                gpu_util_max_pct=None,
                sm_clock_mhz_mean=None,
                temp_c_max=None,
                power_w_mean=None,
                throttle_suspected=False,
                sample_count=0,
            )

        baseline_used = (
            self._baseline.used_mib if self._baseline is not None else samples[0].used_mib
        )
        peak_used = max(s.used_mib for s in samples)
        free_min = min(s.free_mib for s in samples)
        total_mib = samples[0].total_mib

        utils = [s.gpu_util_pct for s in samples if s.gpu_util_pct is not None]
        clocks = [s.sm_clock_mhz for s in samples if s.sm_clock_mhz is not None]
        temps = [s.temp_c for s in samples if s.temp_c is not None]
        powers = [s.power_w for s in samples if s.power_w is not None]

        temp_max = max(temps) if temps else None
        throttle = bool(temp_max is not None and temp_max >= self._throttle_temp_c)
        if not throttle and len(clocks) >= MIN_CLOCK_SAMPLES and clocks[0] > 0:
            drop_pct = ((clocks[0] - min(clocks[1:])) / clocks[0]) * PERCENT_SCALE
            if drop_pct > self._throttle_clock_drop_pct:
                throttle = True

        return NvmlSummary(
            driver_version=driver,
            gpu_name=gpu_name,
            used_baseline_mib=round(baseline_used, 2),
            used_peak_mib=round(peak_used, 2),
            vram_delta_mib=round(peak_used - baseline_used, 2),
            free_min_mib=round(free_min, 2),
            total_mib=round(total_mib, 2),
            gpu_util_mean_pct=round(mean(utils), 2) if utils else None,
            gpu_util_max_pct=round(max(utils), 2) if utils else None,
            sm_clock_mhz_mean=round(mean(clocks), 2) if clocks else None,
            temp_c_max=round(temp_max, 2) if temp_max is not None else None,
            power_w_mean=round(mean(powers), 2) if powers else None,
            throttle_suspected=throttle,
            sample_count=len(samples),
        )
