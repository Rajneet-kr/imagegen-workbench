"""Unit tests for SQLite migrations, repositories, PNG tEXt round-trip, and JSONL mirror."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from imagegen.contracts import (
    BenchmarkCell,
    Category,
    DefectAuditRecord,
    GenerationRequest,
    GenerationResult,
    ModelId,
    ProfileId,
    TelemetrySnapshot,
)
from imagegen.storage import (
    SCHEMA_VERSION,
    AuditRepo,
    BenchRepo,
    Database,
    JsonlMirror,
    RunFilter,
    RunRepo,
    TelemetryRepo,
    read_request_metadata,
    save_run_images,
)


def _sample_run(
    run_id: str = "run-001", seed: int = 42
) -> tuple[GenerationRequest, GenerationResult]:
    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)
    req = GenerationRequest(
        request_id=run_id,
        category=Category.ARCHITECTURE,
        model_id=ModelId.SD15,
        profile=ProfileId.P2,
        prompt="symmetrical modern atrium",
        seed=seed,
    )
    snap = TelemetrySnapshot(
        stage="generate",
        latency_ms=410.0,
        wall_ms=430.0,
        it_per_s=24.0,
        torch_alloc_peak_mib=2200.0,
        torch_reserved_peak_mib=2500.0,
        nvml_used_peak_mib=3000.0,
        nvml_used_baseline_mib=500.0,
        nvml_vram_delta_mib=2500.0,
        gpu_util_mean_pct=92.0,
        gpu_util_max_pct=99.0,
        sm_clock_mhz_mean=2100.0,
        temp_c_max=64.0,
        power_w_mean=85.0,
        torch_version="2.14.1+cu130",
        cuda_version="13.0",
        driver_version="610.91",
        gpu_name="RTX 4060",
        sampled_at=now,
    )
    res = GenerationResult(
        run_id=run_id,
        request=req,
        status="ok",
        applied_profile=None,
        effective_width=512,
        effective_height=512,
        effective_steps=25,
        image_paths=[],
        telemetry=snap,
        proxies={"sharpness_lapvar": 120.5},
        created_at=now,
        prompt_hash=req.prompt_hash(),
        library_versions={"torch": "2.14.1+cu130"},
    )
    return req, res


def test_migrations_idempotent_and_path_with_spaces(tmp_path: Path) -> None:
    spaced_dir = tmp_path / "3rd sem DSU" / "Case Study"
    db = Database(spaced_dir / "data" / "studio.db")
    assert db.migrate() == SCHEMA_VERSION
    assert db.migrate() == SCHEMA_VERSION
    assert db.schema_version() == SCHEMA_VERSION


def test_png_text_metadata_roundtrip_with_spaces(tmp_path: Path) -> None:
    spaced_artifacts = tmp_path / "3rd sem DSU" / "artifacts"
    req, res = _sample_run("run-png-1")
    img = Image.new("RGB", (64, 64), color=(10, 20, 30))

    saved = save_run_images([img], req, spaced_artifacts, res.run_id, created_at=res.created_at)
    assert len(saved) == 1
    assert saved[0].path.is_file()

    decoded = read_request_metadata(saved[0].path)
    assert decoded == req


def test_repositories_filters_and_jsonl_mirror(tmp_path: Path) -> None:
    db = Database(tmp_path / "studio.db")
    db.migrate()
    run_repo = RunRepo(db)
    tel_repo = TelemetryRepo(db)
    audit_repo = AuditRepo(db)
    bench_repo = BenchRepo(db)
    mirror = JsonlMirror(tmp_path / "logs")

    req1, res1 = _sample_run("run-1", seed=42)
    img1 = Image.new("RGB", (64, 64), color=(255, 0, 0))
    saved1 = save_run_images(
        [img1], req1, tmp_path / "artifacts", res1.run_id, created_at=res1.created_at
    )
    res1 = res1.model_copy(update={"image_paths": [str(saved1[0].path)]})
    run_repo.save_run(res1, saved1)
    assert res1.telemetry is not None
    tel_repo.save_snapshot(res1.run_id, res1.telemetry)
    mirror.append_run(res1)

    req2, res2 = _sample_run("run-2", seed=99)
    req2 = req2.model_copy(update={"category": Category.PORTRAIT, "model_id": ModelId.SDXL_TURBO})
    res2 = res2.model_copy(update={"request": req2, "status": "degraded"})
    run_repo.save_run(res2)
    mirror.append_run(res2)

    assert run_repo.get_run("run-1") == res1
    assert len(run_repo.list_images("run-1")) == 1
    assert len(tel_repo.list_for_run("run-1")) == 1
    assert len(mirror.read_runs()) == 2

    audit = DefectAuditRecord(
        audit_id="aud-1",
        run_id="run-1",
        image_path=str(saved1[0].path),
        category=Category.ARCHITECTURE,
        model_id=ModelId.SD15,
        defect_codes=["bent_lines"],
        suggested_codes=["over_smoothing"],
        severity=2,
        proxies={"sharpness_lapvar": 120.5},
        proxy_flags={"sharpness_lapvar": "pass"},
        created_at=res1.created_at,
    )
    audit_repo.save_audit(audit, image_id=saved1[0].image_id)
    assert ("bent_lines", True) in audit_repo.list_tags_for_audit("aud-1")
    assert ("over_smoothing", False) in audit_repo.list_tags_for_audit("aud-1")
    assert len(audit_repo.list_audits(defect_code="bent_lines")) == 1

    # Filter queries
    assert [r.run_id for r in run_repo.list_runs(RunFilter(defect_code="bent_lines"))] == ["run-1"]
    assert [r.run_id for r in run_repo.list_runs(RunFilter(model_id=ModelId.SDXL_TURBO))] == [
        "run-2"
    ]
    assert [r.run_id for r in run_repo.list_runs(RunFilter(seed=42))] == ["run-1"]

    # Benchmark repo + JSONL
    bench_repo.save_benchmark_run("bench-1", "name: cs3_main")
    cell = BenchmarkCell(
        benchmark_id="bench-1",
        cell_id="cell-1",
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
        latencies_ms=[100.0],
        latency_median_ms=100.0,
        latency_iqr_ms=0.0,
        peak_torch_alloc_mib=2100.0,
        peak_nvml_delta_mib=2400.0,
        speedup_vs_p0=2.0,
        vram_delta_vs_p0_mib=-1900.0,
        proxies={},
        image_path=None,
        throttle_suspected=False,
        degraded=False,
    )
    bench_repo.save_cell(cell)
    mirror.append_benchmark_cell(cell)
    assert bench_repo.completed_cell_ids("bench-1") == {"cell-1"}
    assert len(bench_repo.list_cells("bench-1")) == 1
    assert len(mirror.read_benchmarks()) == 1
