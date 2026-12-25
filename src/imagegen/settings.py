"""YAML configuration loading and pydantic-settings overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from imagegen.contracts import BenchmarkMatrixConfig, Category, ModelId, ProfileId


class PathsConfig(BaseModel):
    """Filesystem paths (always resolved via pathlib.Path)."""

    model_config = ConfigDict(extra="forbid")

    artifacts_dir: Path = Path("artifacts")
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    results_dir: Path = Path("docs/results")
    db_path: Path = Path("data/studio.db")
    hf_home: Path = Path(r"E:\hf_cache")


class VramConfig(BaseModel):
    """VRAM ceiling, safety margin, and leak tolerances."""

    model_config = ConfigDict(extra="forbid")

    ceiling_mib: float = 7000.0
    safety_margin_mib: float = 512.0
    leak_tolerance_mib: float = 150.0
    reserved_leak_tolerance_mib: float = 300.0
    nvml_poll_interval_ms: int = 50
    throttle_clock_drop_pct: float = 15.0
    throttle_temp_c: float = 85.0


class UiConfig(BaseModel):
    """UI and CUDA runtime defaults."""

    model_config = ConfigDict(extra="forbid")

    default_category: Category = Category.PORTRAIT
    vram_refresh_s: float = 2.0
    cudnn_benchmark: bool = False


class ProfileSpec(BaseModel):
    """Definition of one optimization profile from configs/profiles.yaml."""

    model_config = ConfigDict(extra="forbid")

    name: str
    dtype: str
    tf32_matmul: bool
    tf32_cudnn: bool
    matmul_precision: str = "high"
    attention: str
    vae_slicing: bool
    vae_tiling: bool
    cpu_offload: str
    description: str = ""


class ModelRegistryEntry(BaseModel):
    """Entry in configs/models.yaml."""

    model_config = ConfigDict(extra="allow")

    family: str
    repo: str
    subfolder: str | None = None
    local_dir: Path | None = None
    latent_ch: int | None = None
    scale: float | None = None
    dim_z: int | None = None
    classes: int | None = None
    res: int | None = None
    native_res: int | None = None
    default_steps: int | None = None
    default_cfg: float | None = None
    force_offload: bool = False
    vae_override: ModelId | None = None
    vram_estimate_mib: dict[str, float] = Field(default_factory=dict)
    imagenet_classes: dict[str, int] = Field(default_factory=dict)


class ModelsRegistry(BaseModel):
    """Typed view of configs/models.yaml."""

    model_config = ConfigDict(extra="forbid")

    models: dict[ModelId, ModelRegistryEntry]
    aux_models: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def resolve_biggan_class_index(self, name_or_index: str | int) -> int:
        """Resolve an ImageNet class index without requiring nltk/WordNet."""
        entry = self.models[ModelId.BIGGAN_DEEP_256]
        max_cls = (entry.classes or 1000) - 1
        if isinstance(name_or_index, int):
            if not 0 <= name_or_index <= max_cls:
                raise ValueError(f"ImageNet class index {name_or_index} out of range 0..{max_cls}")
            return name_or_index
        stripped = name_or_index.strip()
        if stripped.isdigit():
            idx = int(stripped)
            if not 0 <= idx <= max_cls:
                raise ValueError(f"ImageNet class index {idx} out of range 0..{max_cls}")
            return idx
        lowered = stripped.lower()
        for label, idx in entry.imagenet_classes.items():
            if label.lower() == lowered:
                return idx
        raise KeyError(f"Unknown BigGAN ImageNet class label: {name_or_index!r}")


class AppSettings(BaseSettings):
    """Top-level application settings loaded from YAML and overridden by .env / env vars."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    paths: PathsConfig = Field(default_factory=PathsConfig)
    offline: bool = False
    vram: VramConfig = Field(default_factory=VramConfig)
    ui: UiConfig = Field(default_factory=UiConfig)

    hf_home: Path | None = Field(default=None, validation_alias="HF_HOME")
    hf_hub_offline: bool | None = Field(default=None, validation_alias="HF_HUB_OFFLINE")
    studio_db_path: Path | None = Field(default=None, validation_alias="STUDIO_DB_PATH")

    def model_post_init(self, __context: Any) -> None:
        """Apply flat env overrides (.env) onto structured sub-configs."""
        if self.hf_home is not None:
            self.paths.hf_home = self.hf_home
        if self.studio_db_path is not None:
            self.paths.db_path = self.studio_db_path
        if self.hf_hub_offline is not None:
            self.offline = self.hf_hub_offline


def _read_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in YAML file {path}")
    return raw


def load_settings(settings_yaml: Path = Path("configs/settings.yaml")) -> AppSettings:
    """Load AppSettings from YAML with .env / environment variable overrides."""
    data = _read_yaml(settings_yaml) if settings_yaml.is_file() else {}
    return AppSettings(**data)


def load_models_registry(path: Path = Path("configs/models.yaml")) -> ModelsRegistry:
    """Load and validate configs/models.yaml."""
    return ModelsRegistry(**_read_yaml(path))


def load_profiles(path: Path = Path("configs/profiles.yaml")) -> dict[ProfileId, ProfileSpec]:
    """Load and validate configs/profiles.yaml."""
    raw = _read_yaml(path)
    raw_profiles = raw.get("profiles", {})
    return {ProfileId(k): ProfileSpec(**v) for k, v in raw_profiles.items()}


def load_categories(path: Path = Path("configs/categories.yaml")) -> dict[Category, dict[str, Any]]:
    """Load configs/categories.yaml keyed by Category enum."""
    raw = _read_yaml(path)
    return {Category(k): v for k, v in raw.items()}


def load_defect_taxonomy(path: Path = Path("configs/defect_taxonomy.yaml")) -> dict[str, Any]:
    """Load configs/defect_taxonomy.yaml."""
    return _read_yaml(path)


def load_metric_thresholds(path: Path = Path("configs/metric_thresholds.yaml")) -> dict[str, Any]:
    """Load configs/metric_thresholds.yaml."""
    return _read_yaml(path)


def load_benchmark_matrix(
    path: Path = Path("configs/benchmark_matrix.yaml"),
) -> BenchmarkMatrixConfig:
    """Load and validate configs/benchmark_matrix.yaml."""
    raw = _read_yaml(path)
    section = raw.get("benchmark", raw)
    return BenchmarkMatrixConfig(**section)
