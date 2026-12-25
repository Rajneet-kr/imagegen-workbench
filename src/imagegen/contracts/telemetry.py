"""Telemetry, applied optimization profile, and ModelManager status contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from imagegen.contracts.enums import ManagerState, ModelId, ProfileId
from imagegen.contracts.request import Base


class TelemetrySnapshot(Base):
    """Measured GPU/CPU timing, memory, and thermal telemetry for one stage."""

    stage: Literal["load", "generate", "decode", "evict", "idle"]
    latency_ms: float | None
    wall_ms: float
    it_per_s: float | None
    torch_alloc_peak_mib: float
    torch_reserved_peak_mib: float
    nvml_used_peak_mib: float
    nvml_used_baseline_mib: float
    nvml_vram_delta_mib: float
    gpu_util_mean_pct: float | None
    gpu_util_max_pct: float | None
    sm_clock_mhz_mean: float | None
    temp_c_max: float | None
    power_w_mean: float | None
    throttle_suspected: bool = False
    torch_version: str
    cuda_version: str
    driver_version: str
    gpu_name: str
    sampled_at: datetime


class AppliedProfile(Base):
    """Exact precision/attention/memory flags resolved on a loaded model."""

    profile: ProfileId
    dtype: Literal["fp32", "fp16", "bf16"]
    tf32_matmul: bool
    tf32_cudnn: bool
    attention: Literal["vanilla", "sdpa"]
    vae_slicing: bool
    vae_tiling: bool
    cpu_offload: Literal["none", "model", "sequential"]


class ManagerStatus(Base):
    """Live snapshot of ModelManager residency and GPU VRAM state."""

    state: ManagerState
    model_id: ModelId | None = None
    profile: ProfileId | None = None
    torch_alloc_mib: float = 0.0
    torch_reserved_mib: float = 0.0
    nvml_used_mib: float | None = None
    nvml_free_mib: float | None = None
    nvml_total_mib: float | None = None
    gpu_util_pct: float | None = None
    temp_c: float | None = None
    error: str | None = None
