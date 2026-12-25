"""Unit tests for Milestone 4: BenchmarkRunner, exporters, throttle, resume, and Tab 4 UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

from imagegen.contracts import (
    AppliedProfile,
    BenchmarkCell,
    Category,
    GenerationRequest,
    ModelId,
    ProfileId,
)
from imagegen.engines import BigGanEngine, SD15Engine, SdxlTurboEngine, VaeEngine
from imagegen.exporters import (
    export_benchmark_charts,
    export_benchmark_csvs,
    generate_summary_markdown,
)
from imagegen.manager import ManagerBackends, ModelManager
from imagegen.metrics import ClipScorer
from imagegen.services import (
    ArenaService,
    BenchmarkRunner,
    LatentService,
    OptimizationService,
    SynthesisService,
    WorkbenchServices,
)
from imagegen.settings import (
    load_benchmark_matrix,
    load_categories,
    load_models_registry,
    load_settings,
)
from imagegen.storage import BenchRepo, Database, JsonlMirror, RunRepo, TelemetryRepo
from imagegen.telemetry import NvmlSample
from imagegen.ui.app import build_app
from tests.fixtures import (
    FakeBigGAN,
    FakeCuda,
    FakeDiffusionPipeline,
    FakeNvml,
    FakeVAE,
)


def _applied(profile: ProfileId) -> AppliedProfile:
    return AppliedProfile(
        profile=profile,
        dtype="fp16" if profile in {ProfileId.P1, ProfileId.P2, ProfileId.P3} else "fp32",
        tf32_matmul=profile != ProfileId.P0,
        tf32_cudnn=profile != ProfileId.P0,
        attention="sdpa" if profile in {ProfileId.P2, ProfileId.P3} else "vanilla",
        vae_slicing=profile in {ProfileId.P2, ProfileId.P3},
        vae_tiling=False,
        cpu_offload="model" if profile == ProfileId.P3 else "none",
    )


def _make_runner_and_services(
    tmp_path: Path,
    *,
    load_counter: list[tuple[ModelId, ProfileId]] | None = None,
    nvml_samples: list[NvmlSample] | None = None,
    oom_first_p1: bool = False,
) -> tuple[BenchmarkRunner, WorkbenchServices, BenchRepo]:
    settings = load_settings(Path("configs/settings.yaml"))
    reg = load_models_registry(Path("configs/models.yaml"))
    categories = load_categories(Path("configs/categories.yaml"))
    db = Database(tmp_path / "m4.db")
    db.migrate()
    run_repo = RunRepo(db)
    tel_repo = TelemetryRepo(db)
    bench_repo = BenchRepo(db)
    mirror = JsonlMirror(tmp_path / "logs")
    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=7500.0, samples=nvml_samples)

    class _CountingSD15(SD15Engine):
        def __init__(self, pipe: Any, prof: AppliedProfile, *, trigger_oom: bool = False) -> None:
            super().__init__(pipe, prof)
            self._trigger_oom = trigger_oom
            self._oom_done = False

        def generate(self, request: GenerationRequest, *, cancel_check: Any = None) -> Any:
            if self._trigger_oom and not self._oom_done:
                self._oom_done = True
                raise torch.cuda.OutOfMemoryError("fake OOM")
            return super().generate(request, cancel_check=cancel_check)

    def _make_sd15(p: ProfileId) -> SD15Engine:
        if load_counter is not None:
            load_counter.append((ModelId.SD15, p))
        return _CountingSD15(
            FakeDiffusionPipeline(), _applied(p), trigger_oom=(oom_first_p1 and p == ProfileId.P1)
        )

    def _make_biggan(p: ProfileId) -> BigGanEngine:
        if load_counter is not None:
            load_counter.append((ModelId.BIGGAN_DEEP_256, p))
        return BigGanEngine(FakeBigGAN(), _applied(p), models_registry=reg)

    def _make_turbo(p: ProfileId) -> SdxlTurboEngine:
        if load_counter is not None:
            load_counter.append((ModelId.SDXL_TURBO, p))
        return SdxlTurboEngine(FakeDiffusionPipeline(), _applied(p), offload_active=True)

    loaders = {
        ModelId.VAE_SD15: lambda p: VaeEngine(ModelId.VAE_SD15, FakeVAE(), _applied(p)),
        ModelId.VAE_SDXL_FIX: lambda p: VaeEngine(ModelId.VAE_SDXL_FIX, FakeVAE(), _applied(p)),
        ModelId.BIGGAN_DEEP_256: _make_biggan,
        ModelId.SD15: _make_sd15,
        ModelId.SDXL_TURBO: _make_turbo,
    }
    mgr = ModelManager(
        loaders=loaders,
        backends=ManagerBackends(nvml=nvml, cuda_cleanup=cuda, cuda_memory=cuda),
    )
    clip = ClipScorer(nvml_backend=nvml)
    runner = BenchmarkRunner(
        manager=mgr,
        clip_scorer=clip,
        bench_repo=bench_repo,
        jsonl_mirror=mirror,
        categories=categories,
        models_registry=reg,
        artifacts_dir=tmp_path / "artifacts",
        nvml_backend=nvml,
        sleep_fn=lambda _s: None,
    )
    synth = SynthesisService(
        manager=mgr,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=mirror,
        artifacts_dir=tmp_path / "artifacts",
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
    opt = OptimizationService(runner=runner, artifacts_dir=tmp_path / "artifacts")
    services = WorkbenchServices(
        settings=settings,
        models_registry=reg,
        categories=categories,
        manager=mgr,
        synthesis=synth,
        arena=arena,
        latent=latent,
        optimization=opt,
    )
    return runner, services, bench_repo


def test_dry_run_plan_ordering_and_unsupported_emission(tmp_path: Path) -> None:
    loads: list[tuple[ModelId, ProfileId]] = []
    runner, _, _ = _make_runner_and_services(tmp_path, load_counter=loads)
    cfg = load_benchmark_matrix(Path("configs/benchmark_matrix.yaml"))

    plan = runner.plan(cfg, only="all")
    assert loads == []  # dry-run never touches GPU/loaders
    assert plan.unsupported_count == 1  # sdxl_turbo P2 in latency_pass
    assert plan.runnable_count == 67  # 7 latency + 60 quality (5*2*3*2)

    # Check (model, profile) grouping minimizes swaps across runnable cells
    runnable_keys = [(c.stage_kind, c.model_id, c.profile) for c in plan.cells if c.supported]
    transitions = sum(
        1 for i in range(1, len(runnable_keys)) if runnable_keys[i] != runnable_keys[i - 1]
    )
    assert transitions + 1 == len(set(runnable_keys))


def test_resume_skips_completed_and_degraded_excluded_from_speedup(tmp_path: Path) -> None:
    loads: list[tuple[ModelId, ProfileId]] = []
    samples = [
        NvmlSample(500.0, 7688.0, 8188.0, sm_clock_mhz=2200.0, temp_c=55.0, power_w=30.0),
        NvmlSample(500.0, 7688.0, 8188.0, sm_clock_mhz=2200.0, temp_c=58.0, power_w=40.0),
        NvmlSample(2500.0, 5688.0, 8188.0, sm_clock_mhz=1600.0, temp_c=65.0, power_w=80.0),
    ]
    runner, _, bench_repo = _make_runner_and_services(
        tmp_path, load_counter=loads, nvml_samples=samples, oom_first_p1=True
    )
    cfg = load_benchmark_matrix(Path("tests/fixtures/bench_tiny.yaml"))
    cfg = cfg.model_copy(
        update={
            "latency_pass": cfg.latency_pass.model_copy(
                update={
                    "models": [ModelId.SD15, ModelId.SDXL_TURBO],
                    "profiles": {
                        ModelId.SD15: [ProfileId.P0, ProfileId.P1, ProfileId.P2],
                        ModelId.SDXL_TURBO: [ProfileId.P0],
                    },
                    "warmup": 0,
                    "repeats": 2,
                }
            )
        }
    )

    out1 = runner.run(cfg, benchmark_id="res-1", only="latency", output_dir=tmp_path / "out1")
    assert any(c.status == "unsupported" and c.model_id == ModelId.SDXL_TURBO for c in out1.cells)
    p1_cell = next(
        c for c in out1.cells if c.model_id == ModelId.SD15 and c.profile == ProfileId.P1
    )
    assert p1_cell.degraded is True
    assert p1_cell.speedup_vs_p0 is None  # degraded excluded from speedup

    p0_cell = next(
        c for c in out1.cells if c.model_id == ModelId.SD15 and c.profile == ProfileId.P0
    )
    assert p0_cell.throttle_suspected is True

    p2_cell = next(
        c for c in out1.cells if c.model_id == ModelId.SD15 and c.profile == ProfileId.P2
    )
    assert p2_cell.status == "ok"
    assert p2_cell.speedup_vs_p0 is not None

    # Resume with same benchmark_id must skip all completed cells and trigger 0 new loads
    loads_before_resume = len(loads)
    assert len(bench_repo.completed_cell_ids("res-1")) == 4
    out2 = runner.run(
        cfg, benchmark_id="res-1", only="latency", resume=True, output_dir=tmp_path / "out2"
    )
    assert len(loads) == loads_before_resume
    assert len(out2.cells) == 4


def test_exporters_produce_valid_csv_png_contact_sheets_and_markdown(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(100, 150, 200)).save(img_path)

    cells = [
        BenchmarkCell(
            benchmark_id="b1",
            cell_id="c0",
            category=Category.ARCHITECTURE,
            model_id=ModelId.SD15,
            profile=ProfileId.P0,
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
            peak_torch_alloc_mib=6200.0,
            peak_nvml_delta_mib=6500.0,
            speedup_vs_p0=1.0,
            vram_delta_vs_p0_mib=0.0,
            proxies={"sharpness_lapvar": 110.0, "color_entropy": 5.5, "clip_score": 0.28},
            image_path=str(img_path),
            throttle_suspected=False,
            degraded=False,
        ),
        BenchmarkCell(
            benchmark_id="b1",
            cell_id="c2",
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
            latencies_ms=[30.0, 32.0],
            latency_median_ms=31.0,
            latency_iqr_ms=2.0,
            peak_torch_alloc_mib=2600.0,
            peak_nvml_delta_mib=3000.0,
            speedup_vs_p0=3.26,
            vram_delta_vs_p0_mib=-3600.0,
            proxies={"sharpness_lapvar": 115.0, "color_entropy": 5.6, "clip_score": 0.29},
            image_path=str(img_path),
            throttle_suspected=False,
            degraded=False,
        ),
    ]
    out_dir = tmp_path / "exports"
    csvs = export_benchmark_csvs(
        cells, out_dir, vae_df=pd.DataFrame({"sigma": [0.0], "psnr_db": [32.0], "ssim": [0.98]})
    )
    charts = export_benchmark_charts(cells, out_dir)
    md = generate_summary_markdown("b1", cells, out_dir, csv_paths=csvs)

    for p in [*csvs.values(), *charts.values(), md]:
        assert p.is_file() and p.stat().st_size > 0
    assert "Claims Supported by Data" in md.read_text(encoding="utf-8")
    assert "contact_sheet_architecture" in charts


def test_tab4_nvidia_lab_constructs_and_matches_arity(tmp_path: Path) -> None:
    _, services, _ = _make_runner_and_services(tmp_path)
    demo = build_app(services)
    assert isinstance(demo, gr.Blocks)
    tab4 = demo._imagegen_tab4  # type: ignore[attr-defined]

    hint, prof_upd, steps_val = tab4["on_model_change"](ModelId.SDXL_TURBO.value)
    assert "P3" in hint
    assert steps_val == 2
    assert prof_upd["value"] == [ProfileId.P0.value, ProfileId.P3.value]

    assert tab4["on_stress_toggle"](True) == (2, 640)
    assert tab4["on_stress_toggle"](False) == (1, 512)

    frames = list(
        tab4["on_run_lab"](
            ModelId.SD15.value,
            [ProfileId.P0.value, ProfileId.P2.value],
            Category.ARCHITECTURE.value,
            "symmetrical marble atrium",
            2,
            256,
            1,
            0,
            1,
            0,
            42,
        )
    )
    assert len(frames) == 2
    final = frames[-1]
    assert len(final) == len(tab4["run_outputs"])
    assert len(final[1]) == 2  # DataFrame with P0 and P2
    assert len(final[5]) == 2  # parity gallery with 2 images
    assert Path(final[7]).is_file()  # csv DownloadButton path
    plt.close("all")
