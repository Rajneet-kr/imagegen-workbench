"""Unit tests for Milestone 5: proxy/OCR metrics, Audit/History/Report services, and Tabs 5-6."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from imagegen.contracts import (
    BenchmarkCell,
    Category,
    GenerationRequest,
    ModelId,
    ProfileId,
    ReportBundleManifest,
)
from imagegen.manager import ManagerBackends, ModelManager
from imagegen.metrics import (
    ClipScorer,
    check_nan_or_constant,
    edge_density,
    evaluate_proxies,
    hough_line_dominance,
    ocr_text_match,
    saturation_stats,
)
from imagegen.services import (
    ArenaService,
    AuditService,
    BenchmarkRunner,
    HistoryService,
    LatentService,
    OptimizationService,
    ReportService,
    SynthesisService,
    WorkbenchServices,
)
from imagegen.settings import (
    load_categories,
    load_defect_taxonomy,
    load_metric_thresholds,
    load_models_registry,
    load_settings,
)
from imagegen.storage import (
    AuditRepo,
    BenchRepo,
    Database,
    JsonlMirror,
    RunFilter,
    RunRepo,
    TelemetryRepo,
)
from imagegen.ui.app import build_app
from tests.fixtures.fakes import FakeCuda, FakeEngine, FakeNvml


def _make_grid_image(size: int = 128) -> Image.Image:
    img = Image.new("RGB", (size, size), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    for pos in range(16, size, 24):
        draw.line([(pos, 0), (pos, size - 1)], fill=(10, 10, 10), width=2)
        draw.line([(0, pos), (size - 1, pos)], fill=(10, 10, 10), width=2)
    return img


def _make_noise_image(size: int = 128, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_proxies_hough_edge_saturation_and_constant_guard() -> None:
    grid = _make_grid_image()
    noise = _make_noise_image()
    flat = Image.new("RGB", (64, 64), color=(128, 128, 128))
    neon = Image.new("RGB", (64, 64), color=(255, 0, 0))

    assert hough_line_dominance(grid) > 0.70
    assert hough_line_dominance(noise) < 0.50
    assert hough_line_dominance(grid) > hough_line_dominance(noise)
    # Multi-orientation starburst pattern spreads across bins -> low dominance
    star = Image.new("RGB", (128, 128), color=(240, 240, 240))
    draw = ImageDraw.Draw(star)
    for deg in range(0, 180, 15):
        rad = np.deg2rad(deg)
        dx, dy = int(55 * np.cos(rad)), int(55 * np.sin(rad))
        draw.line([(64 - dx, 64 - dy), (64 + dx, 64 + dy)], fill=(10, 10, 10), width=2)
    assert hough_line_dominance(star) < 0.25
    assert edge_density(grid) > edge_density(flat)
    assert check_nan_or_constant(flat) is True
    assert check_nan_or_constant(grid) is False
    nan_arr = np.full((32, 32, 3), np.nan, dtype=np.float32)
    assert check_nan_or_constant(nan_arr) is True

    sat_neon = saturation_stats(neon)
    sat_flat = saturation_stats(flat)
    assert sat_neon["clipped_frac"] > 0.9
    assert sat_flat["clipped_frac"] == 0.0
    assert sat_flat["mean"] == pytest.approx(0.0, abs=1e-6)


def test_ocr_match_with_mock_backend() -> None:
    img = Image.new("RGB", (128, 64), color=(255, 255, 255))

    def _fake_ocr_exact(_arr: np.ndarray) -> tuple[list[list[Any]], list[float]]:
        return ([[[[0, 0], [10, 0], [10, 10], [0, 10]], "OPEN 24 HOURS", 0.98]], [0.01])

    def _fake_ocr_garbled(_arr: np.ndarray) -> tuple[list[list[Any]], list[float]]:
        return ([[[[0, 0], [10, 0], [10, 10], [0, 10]], "XQ9Z", 0.40]], [0.01])

    def _fake_ocr_empty(_arr: np.ndarray) -> tuple[None, None]:
        return (None, None)

    assert ocr_text_match(img, ["OPEN 24 HOURS"], ocr_engine=_fake_ocr_exact) == pytest.approx(1.0)
    garbled = ocr_text_match(img, ["OPEN 24 HOURS"], ocr_engine=_fake_ocr_garbled)
    assert garbled is not None and garbled < 0.4
    assert ocr_text_match(img, ["OPEN 24 HOURS"], ocr_engine=_fake_ocr_empty) == 0.0
    assert ocr_text_match(img, [], ocr_engine=_fake_ocr_exact) is None


class _MockClipProc:
    def __call__(
        self,
        *,
        images: list[Image.Image] | None = None,
        text: list[str] | None = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        if images is not None:
            return {"pixel_values": torch.tensor([[1.0, 0.0, 0.0]] * len(images))}
        if text is not None:
            return {"input_ids": torch.ones((len(text), 3), dtype=torch.float32)}
        return {}


class _MockClipModel:
    def to(self, _device: torch.device) -> _MockClipModel:
        return self

    def eval(self) -> None:
        pass

    def get_image_features(self, *, pixel_values: torch.Tensor) -> torch.Tensor:
        return pixel_values

    def get_text_features(self, *, input_ids: torch.Tensor) -> torch.Tensor:
        b = input_ids.shape[0]
        return torch.tensor([[0.9, 0.1, 0.1]] * b, dtype=torch.float32)


def test_clip_attribute_scores() -> None:
    scorer = ClipScorer(
        nvml_backend=FakeNvml(free_mib=512.0),
        model=_MockClipModel(),
        processor=_MockClipProc(),
    )
    img = Image.new("RGB", (32, 32), color=(200, 20, 20))
    scores = scorer.clip_attribute_scores(img, ["a red cube", "a blue sphere"])
    assert set(scores) == {"a red cube", "a blue sphere"}
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_evaluate_proxies_flags_and_unconfirmed_suggestions() -> None:
    thresholds = load_metric_thresholds(Path("configs/metric_thresholds.yaml"))
    proxies = {
        "sharpness_lapvar": 15.0,  # fail (<25) -> over_smoothing
        "color_entropy": 3.0,  # warn (2.0..3.5)
        "hough_dominance": 0.10,  # fail only for architecture -> bent_lines
        "clip_score": 0.25,  # pass
        "ocr_ratio": 0.30,  # ignored for architecture
        "saturation_clipped_frac": 0.40,  # fail -> oversaturation
        "is_constant_or_nan": 0.0,
    }
    flags, suggested = evaluate_proxies(
        proxies,
        category=Category.ARCHITECTURE,
        thresholds=thresholds,
    )
    assert flags["sharpness_lapvar"] == "fail"
    assert flags["color_entropy"] == "warn"
    assert flags["hough_dominance"] == "fail"
    assert flags["clip_score"] == "pass"
    assert "ocr_ratio" not in flags
    assert set(suggested) == {"over_smoothing", "bent_lines", "oversaturation"}


def _build_m5_services(tmp_path: Path) -> tuple[WorkbenchServices, Database]:
    settings = load_settings(Path("configs/settings.yaml"))
    settings.paths.artifacts_dir = tmp_path / "artifacts"
    settings.paths.results_dir = tmp_path / "results"
    reg = load_models_registry(Path("configs/models.yaml"))
    categories = load_categories(Path("configs/categories.yaml"))
    thresholds = load_metric_thresholds(Path("configs/metric_thresholds.yaml"))
    taxonomy = load_defect_taxonomy(Path("configs/defect_taxonomy.yaml"))

    db = Database(tmp_path / "m5.db")
    db.migrate()
    run_repo = RunRepo(db)
    tel_repo = TelemetryRepo(db)
    audit_repo = AuditRepo(db)
    bench_repo = BenchRepo(db)
    mirror = JsonlMirror(tmp_path / "artifacts" / "logs")

    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=7500.0)
    mgr = ModelManager(
        loaders={
            mid: (lambda p, m=mid: FakeEngine(m, p, cuda=cuda, produce_images=True))
            for mid in ModelId
        },
        backends=ManagerBackends(nvml=nvml, cuda_cleanup=cuda, cuda_memory=cuda),
    )
    synth = SynthesisService(
        manager=mgr,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=mirror,
        artifacts_dir=tmp_path / "artifacts",
    )
    clip = ClipScorer(
        nvml_backend=nvml,
        model=_MockClipModel(),
        processor=_MockClipProc(),
    )
    arena = ArenaService(
        manager=mgr,
        synthesis=synth,
        clip_scorer=clip,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=mirror,
        artifacts_dir=tmp_path / "artifacts",
        categories=categories,
        models_registry=reg,
    )
    latent = LatentService(manager=mgr, clip_scorer=clip, models_registry=reg)
    runner = BenchmarkRunner(
        manager=mgr,
        clip_scorer=clip,
        bench_repo=bench_repo,
        jsonl_mirror=mirror,
        categories=categories,
        models_registry=reg,
        artifacts_dir=tmp_path / "artifacts",
    )
    opt = OptimizationService(runner=runner, artifacts_dir=tmp_path / "artifacts")
    audit = AuditService(
        run_repo=run_repo,
        audit_repo=audit_repo,
        thresholds=thresholds,
        taxonomy=taxonomy,
        categories=categories,
        clip_scorer=clip,
    )
    history = HistoryService(
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        audit_repo=audit_repo,
        synthesis=synth,
        thresholds=thresholds,
    )
    report = ReportService(
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        bench_repo=bench_repo,
        audit_service=audit,
        results_dir=tmp_path / "results",
    )
    services = WorkbenchServices(
        settings=settings,
        models_registry=reg,
        categories=categories,
        manager=mgr,
        synthesis=synth,
        arena=arena,
        latent=latent,
        optimization=opt,
        audit=audit,
        history=history,
        report=report,
    )
    return services, db


def test_audit_history_and_report_bundle_end_to_end(tmp_path: Path) -> None:  # noqa: PLR0915
    services, db = _build_m5_services(tmp_path)
    assert services.audit is not None
    assert services.history is not None
    assert services.report is not None

    req_a = GenerationRequest(
        request_id="run-m5-a",
        category=Category.PORTRAIT,
        model_id=ModelId.SD15,
        profile=ProfileId.P2,
        prompt="studio portrait of an elderly fisherman",
        seed=42,
        steps=10,
        cfg=7.5,
        width=256,
        height=256,
    )
    req_b = req_a.model_copy(
        update={
            "request_id": "run-m5-b",
            "category": Category.ARCHITECTURE,
            "seed": 99,
            "cfg": 9.0,
        }
    )
    res_a = services.synthesis.generate(req_a)
    res_b = services.synthesis.generate(req_b)
    assert res_a.status == "ok" and res_b.status == "ok"

    # Run proxy metrics -> suggestions stay unconfirmed until saved with confirmed defect_codes
    insp = services.audit.run_proxy_metrics(run_id=res_a.run_id)
    assert "sharpness_lapvar" in insp.proxies
    assert insp.annotated_image.size == (256, 256)

    saved_audit = services.audit.save_audit(
        run_id=res_a.run_id,
        image_path=insp.image_path,
        category=Category.PORTRAIT,
        model_id=ModelId.SD15,
        defect_codes=["extra_fingers"],
        severity=2,
        notes="Six fingers visible",
        suggested_codes=["over_smoothing"],
        proxies=insp.proxies,
        proxy_flags=insp.proxy_flags,
    )
    audit_repo = AuditRepo(db)
    tag_map = dict(audit_repo.list_tags_for_audit(saved_audit.audit_id))
    assert tag_map["extra_fingers"] is True
    assert tag_map["over_smoothing"] is False

    counts = services.audit.defect_counts_by_category(confirmed_only=True)
    assert counts == [{"category": "portrait", "defect_code": "extra_fingers", "count": 1}]
    lim_text = services.audit.generate_limitations_paragraph()
    assert "extra_fingers" in lim_text
    assert "1/1 sample(s)" in lim_text

    # History queries, diff, and reproduce determinism check
    filtered = services.history.query_runs(RunFilter(defect_code="extra_fingers"))
    assert [r.run_id for r in filtered] == [res_a.run_id]

    diff = services.history.diff_runs(res_a.run_id, res_b.run_id)
    changed_keys = {row["parameter"] for row in diff.changed_params}
    assert {"seed", "cfg", "category"}.issubset(changed_keys)
    assert diff.ssim is not None and 0.0 <= diff.ssim <= 1.0

    repro = services.history.reproduce_run(res_a.run_id)
    assert repro.exact_match is True
    assert repro.passes_repro_tolerance is True
    assert "BIT-IDENTICAL" in repro.summary

    # Save one synthetic benchmark cell so benchmark_cells.csv + charts export too
    bench_repo = BenchRepo(db)
    bench_repo.save_benchmark_run("bench_m5", "benchmark: {}")
    bench_repo.save_cell(
        BenchmarkCell(
            cell_id="cell-1",
            benchmark_id="bench_m5",
            category=Category.PORTRAIT,
            model_id=ModelId.SD15,
            profile=ProfileId.P0,
            prompt_id="portrait_01",
            seed=42,
            steps=10,
            cfg=7.5,
            resolution=256,
            batch_size=1,
            status="ok",
            latencies_ms=[1000.0],
            latency_median_ms=1000.0,
            latency_iqr_ms=20.0,
            peak_torch_alloc_mib=2100.0,
            peak_nvml_delta_mib=2500.0,
            speedup_vs_p0=1.0,
            vram_delta_vs_p0_mib=0.0,
            proxies={"sharpness_lapvar": 85.0},
            image_path=None,
            throttle_suspected=False,
            degraded=False,
        )
    )

    manifest = services.report.export_bundle()
    assert isinstance(manifest, ReportBundleManifest)
    assert manifest.zip_path is not None and Path(manifest.zip_path).is_file()

    out_dir = Path(manifest.output_dir)
    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    for heading in (
        "## Objective",
        "## Setup",
        "## Models",
        "## Optimization Results",
        "## Latent-Space Findings",
        "## Defect Analysis",
        "## Limitations",
        "## Improvements",
        "## Reproducibility",
    ):
        assert heading in report_md

    with (out_dir / "runs.csv").open(encoding="utf-8") as fh:
        run_rows = list(csv.DictReader(fh))
    assert len(run_rows) == 3  # res_a, res_b, and reproduced run

    with (out_dir / "defects.csv").open(encoding="utf-8") as fh:
        defect_rows = list(csv.DictReader(fh))
    assert len(defect_rows) == 1
    assert defect_rows[0]["confirmed_codes"] == "extra_fingers"

    with zipfile.ZipFile(manifest.zip_path) as zf:
        archived = set(zf.namelist())
    assert set(manifest.files).issubset(archived)


def test_ui_all_6_tabs_construct_and_m5_handler_arities(tmp_path: Path) -> None:
    services, _ = _build_m5_services(tmp_path)
    req = GenerationRequest(
        request_id="ui-m5-run",
        category=Category.PORTRAIT,
        model_id=ModelId.SD15,
        profile=ProfileId.P2,
        prompt="studio portrait",
        seed=42,
        steps=2,
        cfg=7.5,
        width=256,
        height=256,
    )
    res = services.synthesis.generate(req)

    demo = build_app(services)
    assert isinstance(demo, gr.Blocks)
    for idx in range(1, 7):
        assert hasattr(demo, f"_imagegen_tab{idx}")

    tab5 = demo._imagegen_tab5  # type: ignore[attr-defined]
    sel_out = tab5["on_select_run"](res.run_id)
    assert len(sel_out) == len(tab5["select_outputs"])

    proxy_out = tab5["on_run_proxies"](
        res.run_id,
        None,
        Category.PORTRAIT.value,
        ModelId.SD15.value,
        "studio portrait",
    )
    assert len(proxy_out) == len(tab5["proxy_outputs"])

    state_payload = proxy_out[3]
    save_out = tab5["on_save_audit"](
        res.run_id,
        None,
        Category.PORTRAIT.value,
        ModelId.SD15.value,
        1,
        "Minor finger issue",
        state_payload,
        ["extra_fingers"],
        [],
        [],
        [],
        [],
    )
    assert len(save_out) == len(tab5["save_outputs"])

    tab6 = demo._imagegen_tab6  # type: ignore[attr-defined]
    flt_out = tab6["on_filter_runs"]("all", "all", "all", "all", "all", "")
    assert len(flt_out) == len(tab6["filter_outputs"])

    diff_out = tab6["on_diff_runs"](res.run_id, res.run_id)
    assert len(diff_out) == len(tab6["diff_outputs"])

    exp_out = tab6["on_export_bundle"]()
    assert len(exp_out) == len(tab6["export_outputs"])
