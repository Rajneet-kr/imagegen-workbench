"""Benchmark cell, matrix config, and report bundle manifest contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from imagegen.contracts.enums import Category, ModelId, ProfileId
from imagegen.contracts.request import Base


class BenchmarkCell(Base):
    """Measured or unsupported cell within a reproducible benchmark matrix."""

    benchmark_id: str
    cell_id: str
    category: Category
    model_id: ModelId
    profile: ProfileId
    prompt_id: str
    seed: int
    steps: int
    cfg: float
    resolution: int
    batch_size: int
    status: Literal["ok", "degraded", "oom_failed", "unsupported", "error"]
    latencies_ms: list[float]
    latency_median_ms: float | None
    latency_iqr_ms: float | None
    peak_torch_alloc_mib: float | None
    peak_nvml_delta_mib: float | None
    speedup_vs_p0: float | None
    vram_delta_vs_p0_mib: float | None
    proxies: dict[str, float]
    image_path: str | None
    throttle_suspected: bool
    degraded: bool


class QualityPassConfig(Base):
    """Quality-pass sub-matrix configuration."""

    enabled: bool = True
    models: list[ModelId]
    profiles: dict[ModelId, list[ProfileId]]
    steps: dict[ModelId, int] = Field(default_factory=dict)
    cfg: dict[ModelId, float] = Field(default_factory=dict)
    scheduler: dict[ModelId, str] = Field(default_factory=dict)
    truncation: float = 0.6


class LatencyPassConfig(Base):
    """Isolated latency-pass sub-matrix configuration."""

    enabled: bool = True
    category: Category = Category.ARCHITECTURE
    models: list[ModelId]
    profiles: dict[ModelId, list[ProfileId]]
    warmup: int = Field(2, ge=0)
    repeats: int = Field(5, ge=1)
    cooldown_s: int = Field(20, ge=0)
    steps: dict[ModelId, int] = Field(default_factory=dict)


class VaePassConfig(Base):
    """VAE noise sweep sub-matrix configuration."""

    enabled: bool = True
    noise_sigmas: list[float] = Field(default_factory=lambda: [0.0, 0.1, 0.25, 0.5, 1.0, 1.5])
    images: int = Field(5, ge=1)


class BenchmarkMatrixConfig(Base):
    """Typed representation of configs/benchmark_matrix.yaml."""

    name: str
    seeds: list[int]
    prompts_per_category: int = Field(2, ge=1)
    resolution: int = Field(512, ge=256, le=768, multiple_of=8)
    batch_size: int = Field(1, ge=1, le=4)
    quality_pass: QualityPassConfig
    latency_pass: LatencyPassConfig
    ablations: dict[str, Any] = Field(default_factory=dict)
    vae_pass: VaePassConfig = Field(default_factory=VaePassConfig)
    output_dir: str = "docs/results/cs3_main"
    fail_fast: bool = False


class ReportBundleManifest(Base):
    """Manifest describing an exported report bundle directory and zip archive."""

    bundle_id: str
    created_at: datetime
    output_dir: str
    zip_path: str | None = None
    files: list[str] = Field(default_factory=list)
    run_count: int = 0
    audit_count: int = 0
    benchmark_id: str | None = None
