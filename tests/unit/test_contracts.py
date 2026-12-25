"""Unit tests for Pydantic v2 contracts and prompt_hash sensitivity."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from imagegen.contracts import (
    AppliedProfile,
    BenchmarkCell,
    BenchmarkRequest,
    Category,
    DefectAuditRecord,
    DiffusionInterpRequest,
    GanSweepRequest,
    GenerationRequest,
    GenerationResult,
    ManagerState,
    ManagerStatus,
    ModelId,
    ProfileId,
    ReportBundleManifest,
    SchedulerId,
    TelemetrySnapshot,
    VaeRoundtripRequest,
)


def _base_req() -> GenerationRequest:
    return GenerationRequest(
        request_id="run-1",
        category=Category.PORTRAIT,
        model_id=ModelId.SD15,
        profile=ProfileId.P2,
        prompt="studio portrait of an elderly fisherman",
        negative_prompt="blurry",
        seed=42,
        steps=25,
        cfg=7.5,
        scheduler=SchedulerId.DPMPP_2M,
        width=512,
        height=512,
        num_images=1,
    )


def test_extra_fields_forbidden_across_contracts() -> None:
    with pytest.raises(ValidationError):
        GenerationRequest(
            request_id="r1",
            category=Category.PORTRAIT,
            model_id=ModelId.SD15,
            unexpected_field=123,  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        ManagerStatus(state=ManagerState.UNLOADED, extra_key="nope")  # type: ignore[call-arg]


def test_generation_request_bounds_and_multiple_of_eight() -> None:
    with pytest.raises(ValidationError):
        GenerationRequest(
            request_id="r1",
            category=Category.ARCHITECTURE,
            model_id=ModelId.SD15,
            width=510,
        )
    with pytest.raises(ValidationError):
        GenerationRequest(
            request_id="r1",
            category=Category.ARCHITECTURE,
            model_id=ModelId.SD15,
            height=514,
        )
    with pytest.raises(ValidationError):
        GenerationRequest(
            request_id="r1",
            category=Category.WILDLIFE_LANDSCAPE,
            model_id=ModelId.BIGGAN_DEEP_256,
            truncation=0.05,
        )
    with pytest.raises(ValidationError):
        GenerationRequest(
            request_id="r1",
            category=Category.WILDLIFE_LANDSCAPE,
            model_id=ModelId.BIGGAN_DEEP_256,
            truncation=1.2,
        )


def test_prompt_hash_stable_and_sensitive_to_every_parameter() -> None:
    base = _base_req()
    same = base.model_copy(update={"request_id": "run-999"})
    assert base.prompt_hash() == same.prompt_hash()
    assert len(base.prompt_hash()) == 64

    mutations = [
        {"category": Category.ARCHITECTURE},
        {"model_id": ModelId.SDXL_TURBO},
        {"profile": ProfileId.P0},
        {"prompt": "different prompt"},
        {"negative_prompt": "cartoon"},
        {"imagenet_class": 292},
        {"truncation": 0.8},
        {"seed": 1234},
        {"steps": 30},
        {"cfg": 5.0},
        {"scheduler": SchedulerId.DDIM},
        {"width": 384},
        {"height": 448},
        {"num_images": 2},
        {"init_latents_ref": "artifacts/latents/a.pt"},
    ]
    base_hash = base.prompt_hash()
    for patch in mutations:
        changed = base.model_copy(update=patch)
        assert changed.prompt_hash() != base_hash, f"Hash did not change for {patch}"


def test_explorer_audit_benchmark_and_result_contracts() -> None:
    vae_req = VaeRoundtripRequest(request_id="v1", image_path="data/ref.png")
    gan_req = GanSweepRequest(request_id="g1", imagenet_class="tiger")
    diff_req = DiffusionInterpRequest(request_id="d1", prompt="a misty valley")
    bench_req = BenchmarkRequest(benchmark_id="b1", dry_run=True)
    assert vae_req.use_mean is True
    assert gan_req.psi_steps == 6
    assert diff_req.scheduler == SchedulerId.DDIM
    assert bench_req.only == "all"

    now = datetime.now(UTC)
    snap = TelemetrySnapshot(
        stage="generate",
        latency_ms=120.5,
        wall_ms=135.0,
        it_per_s=8.3,
        torch_alloc_peak_mib=1024.0,
        torch_reserved_peak_mib=1200.0,
        nvml_used_peak_mib=1800.0,
        nvml_used_baseline_mib=500.0,
        nvml_vram_delta_mib=1300.0,
        gpu_util_mean_pct=90.0,
        gpu_util_max_pct=98.0,
        sm_clock_mhz_mean=2100.0,
        temp_c_max=65.0,
        power_w_mean=80.0,
        torch_version="2.14.1+cu130",
        cuda_version="13.0",
        driver_version="610.91",
        gpu_name="RTX 4060",
        sampled_at=now,
    )
    prof = AppliedProfile(
        profile=ProfileId.P2,
        dtype="fp16",
        tf32_matmul=True,
        tf32_cudnn=True,
        attention="sdpa",
        vae_slicing=True,
        vae_tiling=False,
        cpu_offload="none",
    )
    res = GenerationResult(
        run_id="run-1",
        request=_base_req(),
        status="ok",
        applied_profile=prof,
        effective_width=512,
        effective_height=512,
        effective_steps=25,
        image_paths=[],
        telemetry=snap,
        created_at=now,
        prompt_hash=_base_req().prompt_hash(),
        library_versions={"torch": "2.14.1+cu130"},
    )
    assert res.status == "ok"

    audit = DefectAuditRecord(
        audit_id="a1",
        run_id="run-1",
        image_path="artifacts/images/2026-12/run-1_0.png",
        category=Category.PORTRAIT,
        model_id=ModelId.SD15,
        defect_codes=["extra_fingers"],
        severity=2,
        proxies={"sharpness_lapvar": 85.0},
        proxy_flags={"sharpness_lapvar": "pass"},
        created_at=now,
    )
    assert audit.severity == 2

    cell = BenchmarkCell(
        benchmark_id="b1",
        cell_id="c1",
        category=Category.ARCHITECTURE,
        model_id=ModelId.SD15,
        profile=ProfileId.P2,
        prompt_id="arch_01",
        seed=42,
        steps=25,
        cfg=7.5,
        resolution=512,
        batch_size=1,
        status="ok",
        latencies_ms=[100.0, 102.0],
        latency_median_ms=101.0,
        latency_iqr_ms=2.0,
        peak_torch_alloc_mib=2100.0,
        peak_nvml_delta_mib=2400.0,
        speedup_vs_p0=2.1,
        vram_delta_vs_p0_mib=-1900.0,
        proxies={"clip_score": 0.28},
        image_path=None,
        throttle_suspected=False,
        degraded=False,
    )
    assert cell.status == "ok"

    manifest = ReportBundleManifest(
        bundle_id="bun-1",
        created_at=now,
        output_dir="docs/results/bundle_1",
        files=["report.md"],
    )
    assert manifest.files == ["report.md"]
