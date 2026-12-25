"""Unit tests for YAML configuration loading, env overrides, and BigGAN indices."""

from __future__ import annotations

from pathlib import Path

import pytest

from imagegen.contracts import Category, ModelId, ProfileId
from imagegen.settings import (
    load_benchmark_matrix,
    load_categories,
    load_defect_taxonomy,
    load_metric_thresholds,
    load_models_registry,
    load_profiles,
    load_settings,
)


def test_all_yaml_configs_load_cleanly() -> None:
    settings = load_settings(Path("configs/settings.yaml"))
    assert settings.vram.ceiling_mib == 7000.0
    assert settings.vram.safety_margin_mib == 512.0
    assert settings.vram.leak_tolerance_mib == 150.0
    assert isinstance(settings.paths.artifacts_dir, Path)
    assert isinstance(settings.paths.db_path, Path)

    models = load_models_registry(Path("configs/models.yaml"))
    assert models.models[ModelId.SD15].repo == "stable-diffusion-v1-5/stable-diffusion-v1-5"
    assert models.models[ModelId.SDXL_TURBO].force_offload is True

    profiles = load_profiles(Path("configs/profiles.yaml"))
    assert set(profiles.keys()) == {
        ProfileId.P0,
        ProfileId.P1B,
        ProfileId.P1,
        ProfileId.P2,
        ProfileId.P3,
    }
    assert profiles[ProfileId.P0].tf32_matmul is False
    assert profiles[ProfileId.P0].attention == "vanilla"
    assert profiles[ProfileId.P2].attention == "sdpa"

    categories = load_categories(Path("configs/categories.yaml"))
    assert set(categories.keys()) == set(Category)

    taxonomy = load_defect_taxonomy(Path("configs/defect_taxonomy.yaml"))
    assert "anatomy" in taxonomy["categories"]

    thresholds = load_metric_thresholds(Path("configs/metric_thresholds.yaml"))
    assert thresholds["tolerances"]["leak_tolerance_mib"] == 150.0

    matrix = load_benchmark_matrix(Path("configs/benchmark_matrix.yaml"))
    assert matrix.name == "cs3_main"
    assert matrix.quality_pass.enabled is True
    assert matrix.latency_pass.warmup == 2


def test_biggan_imagenet_class_resolution_no_nltk() -> None:
    models = load_models_registry(Path("configs/models.yaml"))
    categories = load_categories(Path("configs/categories.yaml"))

    for cat, spec in categories.items():
        classes = spec["biggan"]["classes"]
        expected_indices = spec["biggan"]["class_indices"]
        assert len(classes) == len(expected_indices), f"Mismatch in {cat}"
        for name, expected_idx in zip(classes, expected_indices, strict=True):
            assert models.resolve_biggan_class_index(name) == expected_idx
            assert models.resolve_biggan_class_index(expected_idx) == expected_idx
            assert models.resolve_biggan_class_index(str(expected_idx)) == expected_idx

    with pytest.raises(KeyError):
        models.resolve_biggan_class_index("nonexistent_imagenet_label")
    with pytest.raises(ValueError):
        models.resolve_biggan_class_index(1000)


def test_env_overrides_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_db = tmp_path / "custom.db"
    custom_hf = tmp_path / "hf_cache"
    monkeypatch.setenv("STUDIO_DB_PATH", str(custom_db))
    monkeypatch.setenv("HF_HOME", str(custom_hf))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    settings = load_settings(Path("configs/settings.yaml"))
    assert settings.paths.db_path == custom_db
    assert settings.paths.hf_home == custom_hf
    assert settings.offline is True
