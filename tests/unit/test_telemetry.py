"""Unit tests for Telemetry (CudaTimer fallback, NvmlSampler, MemoryTracker)."""

from __future__ import annotations

import time

from imagegen.telemetry import (
    CudaTimer,
    MemoryTracker,
    NvmlSample,
    NvmlSampler,
    TelemetryCollector,
)
from tests.fixtures import FakeCuda, FakeNvml


def test_cuda_timer_cpu_fallback() -> None:
    with CudaTimer(use_cuda=False) as timer:
        time.sleep(0.01)
    assert timer.cuda_ms is None
    assert timer.wall_ms >= 5.0
    assert timer.elapsed_ms == timer.wall_ms


def test_nvml_sampler_delta_and_throttle_detection() -> None:
    samples = [
        NvmlSample(
            500.0, 7688.0, 8188.0, gpu_util_pct=10.0, sm_clock_mhz=2200.0, temp_c=50.0, power_w=20.0
        ),
        NvmlSample(
            2500.0,
            5688.0,
            8188.0,
            gpu_util_pct=95.0,
            sm_clock_mhz=2150.0,
            temp_c=68.0,
            power_w=85.0,
        ),
        NvmlSample(
            2100.0,
            6088.0,
            8188.0,
            gpu_util_pct=80.0,
            sm_clock_mhz=1700.0,
            temp_c=72.0,
            power_w=70.0,
        ),
    ]
    fake_nvml = FakeNvml(samples=samples)
    sampler = NvmlSampler(backend=fake_nvml, interval_ms=10, throttle_clock_drop_pct=15.0)
    sampler.start()
    time.sleep(0.03)
    summary = sampler.stop()

    assert summary.used_baseline_mib == 500.0
    assert summary.used_peak_mib == 2500.0
    assert summary.vram_delta_mib == 2000.0
    assert summary.throttle_suspected is True
    assert summary.driver_version == "610.91"


def test_telemetry_collector_combines_timer_memory_and_nvml() -> None:
    fake_cuda = FakeCuda()
    fake_cuda.allocate(256 * 1024 * 1024)
    fake_nvml = FakeNvml(
        samples=[
            NvmlSample(
                400.0,
                7788.0,
                8188.0,
                gpu_util_pct=10.0,
                sm_clock_mhz=2100.0,
                temp_c=45.0,
                power_w=25.0,
            ),
            NvmlSample(
                1400.0,
                6788.0,
                8188.0,
                gpu_util_pct=90.0,
                sm_clock_mhz=2050.0,
                temp_c=55.0,
                power_w=80.0,
            ),
        ]
    )
    collector = TelemetryCollector(
        stage="generate",
        num_steps=10,
        timer=CudaTimer(use_cuda=False),
        sampler=NvmlSampler(backend=fake_nvml, interval_ms=10),
        memory_tracker=MemoryTracker(backend=fake_cuda),
    )
    with collector:
        time.sleep(0.015)

    snap = collector.snapshot
    assert snap is not None
    assert snap.stage == "generate"
    assert snap.latency_ms is None
    assert snap.wall_ms >= 5.0
    assert snap.it_per_s is not None and snap.it_per_s > 0.0
    assert snap.torch_alloc_peak_mib == 256.0
    assert snap.nvml_vram_delta_mib == 1000.0
