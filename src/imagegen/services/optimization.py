"""Shared BenchmarkRunner and OptimizationService backing Tab 4 and scripts/run_benchmark.py."""

from __future__ import annotations

import hashlib
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_pretrained_biggan import one_hot_from_int

from imagegen.contracts import (
    BenchmarkCell,
    BenchmarkMatrixConfig,
    Category,
    GenerationRequest,
    GenerationResult,
    LatencyPassConfig,
    ModelId,
    ProfileId,
    QualityPassConfig,
    SchedulerId,
)
from imagegen.exporters import (
    build_latency_bar_figure,
    build_speedup_bar_figure,
    build_vram_bar_figure,
    export_benchmark_charts,
    export_benchmark_csvs,
    export_lab_csv,
    export_lab_markdown,
    generate_summary_markdown,
)
from imagegen.latent import inject_gaussian_noise, plan_truncation_sweep
from imagegen.logging_setup import get_logger
from imagegen.manager import (
    ModelManager,
    OomContext,
    OomLadderConfig,
    build_pipeline_oom_callbacks,
    run_with_oom_ladder,
)
from imagegen.metrics import (
    ClipScorer,
    color_entropy,
    compute_psnr,
    compute_ssim,
    laplacian_variance,
)
from imagegen.optimization import precision_scope
from imagegen.settings import ModelsRegistry
from imagegen.storage import BenchRepo, JsonlMirror, save_run_images
from imagegen.telemetry import NvmlBackend, NvmlSampler, TelemetryCollector

PERCENT_SCALE = 100.0
MIN_CLOCK_SAMPLES = 2
IQR_LOW_PCT = 25.0
IQR_HIGH_PCT = 75.0
DEFAULT_CLOCK_DROP_PCT = 15.0
DEFAULT_TEMP_C = 85.0
CELL_ID_HEX_LEN = 16


def check_support_matrix(model_id: ModelId, profile: ProfileId) -> tuple[bool, str | None]:
    """Return (supported, reason) for (model_id, profile) on the 8 GB RTX 4060."""
    if model_id == ModelId.SDXL_TURBO and profile != ProfileId.P3:
        return (
            False,
            "unsupported_expected_oom: SDXL-Turbo exceeds 8 GB ceiling without P3 CPU offload",
        )
    if model_id == ModelId.BIGGAN_DEEP_256 and profile in {ProfileId.P2, ProfileId.P3}:
        return False, "n/a: BigGAN has no SDPA attention or VAE slicing/offload stages"
    return True, None


def compute_cell_id(  # noqa: PLR0913, PLR0917
    stage_kind: str,
    model_id: ModelId,
    profile: ProfileId,
    prompt_id: str,
    seed: int,
    steps: int,
    cfg: float,
    resolution: int,
) -> str:
    """Compute deterministic sha1 cell_id per SDD Section 6.2."""
    core = f"{model_id.value}|{profile.value}|{prompt_id}|{seed}|{steps}|{cfg}|{resolution}"
    raw = core if stage_kind == "latency" else f"{stage_kind}|{core}"
    return hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[:CELL_ID_HEX_LEN]


@dataclass(frozen=True)
class PlannedCell:
    """Expanded benchmark cell specification before execution."""

    stage_kind: str
    cell_id: str
    category: Category
    model_id: ModelId
    profile: ProfileId
    prompt_id: str
    prompt_text: str
    imagenet_class: str | int | None
    seed: int
    steps: int
    cfg: float
    scheduler: SchedulerId
    truncation: float
    resolution: int
    batch_size: int
    supported: bool
    unsupported_reason: str | None = None


@dataclass(frozen=True)
class BenchmarkPlan:
    """Dry-run expansion summary produced without touching the GPU."""

    benchmark_id: str
    cells: list[PlannedCell]
    runnable_count: int
    unsupported_count: int
    estimated_model_swaps: int


@dataclass(frozen=True)
class BenchmarkRunOutcome:
    """Complete outputs produced by BenchmarkRunner.run()."""

    benchmark_id: str
    cells: list[BenchmarkCell]
    vae_df: pd.DataFrame | None
    ablations: dict[str, pd.DataFrame]
    csv_paths: dict[str, Path] = field(default_factory=dict)
    chart_paths: dict[str, Path] = field(default_factory=dict)
    summary_md_path: Path | None = None


@dataclass(frozen=True)
class LabRunOutcome:
    """Outputs rendered by Tab 4 (NVIDIA Optimization Lab)."""

    table: pd.DataFrame
    latency_fig: Any
    vram_fig: Any
    speedup_fig: Any
    parity_gallery: list[tuple[Image.Image, str]]
    parity_df: pd.DataFrame
    csv_path: Path
    chart_path: Path
    markdown_snippet: str
    markdown_path: Path


def _synthetic_vae_image(seed: int, size: int = 512) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    r = ((xx / max(1, size - 1)) * 255.0).astype(np.uint8)
    g = ((yy / max(1, size - 1)) * 255.0).astype(np.uint8)
    b = rng.integers(32, 224, size=(size, size), dtype=np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")


def _prompt_entries(cat_spec: dict[str, Any], limit: int) -> list[tuple[str, str]]:
    raw = cat_spec.get("prompts", [])
    out: list[tuple[str, str]] = []
    for idx, item in enumerate(raw[:limit]):
        if isinstance(item, dict):
            out.append((str(item.get("id", f"p_{idx}")), str(item.get("text", ""))))
        else:
            out.append((f"p_{idx}", str(item)))
    return out


def _detect_throttle(
    clocks: list[float],
    temps: list[float],
    flags: list[bool],
    *,
    drop_pct_limit: float,
    temp_limit: float,
) -> bool:
    if any(flags):
        return True
    if temps and max(temps) >= temp_limit:
        return True
    if len(clocks) >= MIN_CLOCK_SAMPLES and clocks[0] > 0:
        drop_pct = ((clocks[0] - min(clocks[1:])) / clocks[0]) * PERCENT_SCALE
        if drop_pct > drop_pct_limit:
            return True
    return False


class BenchmarkRunner:
    """Shared deterministic benchmark executor used by Tab 4 and scripts/run_benchmark.py."""

    def __init__(  # noqa: PLR0913
        self,
        manager: ModelManager,
        clip_scorer: ClipScorer,
        *,
        bench_repo: BenchRepo,
        jsonl_mirror: JsonlMirror,
        categories: dict[Category, dict[str, Any]],
        models_registry: ModelsRegistry,
        artifacts_dir: Path,
        nvml_backend: NvmlBackend | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        throttle_clock_drop_pct: float = DEFAULT_CLOCK_DROP_PCT,
        throttle_temp_c: float = DEFAULT_TEMP_C,
    ) -> None:
        self._manager = manager
        self._clip = clip_scorer
        self._bench_repo = bench_repo
        self._jsonl = jsonl_mirror
        self._categories = categories
        self._registry = models_registry
        self._artifacts_dir = Path(artifacts_dir)
        self._nvml_backend = nvml_backend
        self._sleep = sleep_fn
        self._throttle_clock_drop_pct = throttle_clock_drop_pct
        self._throttle_temp_c = throttle_temp_c
        self._log = get_logger(__name__)

    def plan(
        self,
        config: BenchmarkMatrixConfig,
        *,
        benchmark_id: str | None = None,
        only: str = "all",
    ) -> BenchmarkPlan:
        """Expand config into ordered PlannedCells without loading models or touching GPU."""
        bid = benchmark_id or config.name
        planned: list[PlannedCell] = []

        if only in {"all", "latency"} and config.latency_pass.enabled:
            planned.extend(self._plan_latency(config))
        if only in {"all", "quality"} and config.quality_pass.enabled:
            planned.extend(self._plan_quality(config))

        supported_cells = sorted(
            (c for c in planned if c.supported),
            key=lambda c: (
                c.stage_kind,
                c.model_id.value,
                c.profile.value,
                c.category.value,
                c.seed,
            ),
        )
        unsupported_cells = [c for c in planned if not c.supported]
        ordered = supported_cells + unsupported_cells

        swaps = 0
        prev_key: tuple[ModelId, ProfileId] | None = None
        for cell in supported_cells:
            key = (cell.model_id, cell.profile)
            if key != prev_key:
                swaps += 1
                prev_key = key

        return BenchmarkPlan(
            benchmark_id=bid,
            cells=ordered,
            runnable_count=len(supported_cells),
            unsupported_count=len(unsupported_cells),
            estimated_model_swaps=swaps,
        )

    def _plan_latency(self, config: BenchmarkMatrixConfig) -> list[PlannedCell]:
        lp = config.latency_pass
        cat = lp.category
        cat_spec = self._categories.get(cat, {})
        prompts = _prompt_entries(cat_spec, 1)
        prompt_id, prompt_text = prompts[0] if prompts else ("lat_01", "modern marble atrium")
        classes = cat_spec.get("biggan", {}).get("classes", ["palace"])
        bg_class = classes[0] if classes else "palace"
        seed = config.seeds[0] if config.seeds else 42

        cells: list[PlannedCell] = []
        for model_id in lp.models:
            profiles = lp.profiles.get(model_id, [])
            steps = lp.steps.get(model_id, 1 if model_id == ModelId.BIGGAN_DEEP_256 else 25)
            cfg = 0.0 if model_id in {ModelId.SDXL_TURBO, ModelId.BIGGAN_DEEP_256} else 7.5
            res_px = 256 if model_id == ModelId.BIGGAN_DEEP_256 else config.resolution
            for prof in profiles:
                ok, reason = check_support_matrix(model_id, prof)
                cells.append(
                    PlannedCell(
                        stage_kind="latency",
                        cell_id=compute_cell_id(
                            "latency", model_id, prof, prompt_id, seed, steps, cfg, res_px
                        ),
                        category=cat,
                        model_id=model_id,
                        profile=prof,
                        prompt_id=prompt_id,
                        prompt_text=prompt_text,
                        imagenet_class=bg_class,
                        seed=seed,
                        steps=steps,
                        cfg=cfg,
                        scheduler=SchedulerId.DPMPP_2M,
                        truncation=config.quality_pass.truncation,
                        resolution=res_px,
                        batch_size=config.batch_size,
                        supported=ok,
                        unsupported_reason=reason,
                    )
                )
        return cells

    def _plan_quality(self, config: BenchmarkMatrixConfig) -> list[PlannedCell]:
        qp = config.quality_pass
        cells: list[PlannedCell] = []
        for cat in Category:
            cat_spec = self._categories.get(cat, {})
            prompts = _prompt_entries(cat_spec, config.prompts_per_category)
            classes = cat_spec.get("biggan", {}).get("classes", ["tiger"])
            for model_id in qp.models:
                profiles = qp.profiles.get(model_id, [ProfileId.P2])
                steps = qp.steps.get(model_id, 1 if model_id == ModelId.BIGGAN_DEEP_256 else 25)
                default_cfg = (
                    0.0 if model_id in {ModelId.SDXL_TURBO, ModelId.BIGGAN_DEEP_256} else 7.5
                )
                cfg = qp.cfg.get(model_id, default_cfg)
                sched = SchedulerId(qp.scheduler.get(model_id, SchedulerId.DPMPP_2M.value))
                res_px = 256 if model_id == ModelId.BIGGAN_DEEP_256 else config.resolution
                for prof in profiles:
                    ok, reason = check_support_matrix(model_id, prof)
                    for p_idx, (prompt_id, prompt_text) in enumerate(prompts):
                        bg_cls = classes[p_idx % len(classes)] if classes else "tiger"
                        for seed in config.seeds:
                            cells.append(
                                PlannedCell(
                                    stage_kind="quality",
                                    cell_id=compute_cell_id(
                                        "quality",
                                        model_id,
                                        prof,
                                        prompt_id,
                                        seed,
                                        steps,
                                        cfg,
                                        res_px,
                                    ),
                                    category=cat,
                                    model_id=model_id,
                                    profile=prof,
                                    prompt_id=prompt_id,
                                    prompt_text=prompt_text,
                                    imagenet_class=bg_cls,
                                    seed=seed,
                                    steps=steps,
                                    cfg=cfg,
                                    scheduler=sched,
                                    truncation=qp.truncation,
                                    resolution=res_px,
                                    batch_size=config.batch_size,
                                    supported=ok,
                                    unsupported_reason=reason,
                                )
                            )
        return cells

    def run(  # noqa: PLR0913
        self,
        config: BenchmarkMatrixConfig,
        *,
        benchmark_id: str | None = None,
        only: str = "all",
        resume: bool = False,
        output_dir: Path | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        capture_images_by_cell: dict[str, Image.Image] | None = None,
        capture_telemetry_by_cell: dict[str, dict[str, float | None]] | None = None,
    ) -> BenchmarkRunOutcome:
        """Execute planned passes, persist cells to SQLite/JSONL, and export outputs."""
        bid = benchmark_id or f"{config.name}_{uuid.uuid4().hex[:8]}"
        out_dir = Path(output_dir) if output_dir is not None else Path(config.output_dir)
        plan = self.plan(config, benchmark_id=bid, only=only)

        self._bench_repo.save_benchmark_run(bid, config.model_dump_json())
        completed_ids = self._bench_repo.completed_cell_ids(bid) if resume else set()

        recorded_cells: list[BenchmarkCell] = []
        if resume:
            recorded_cells.extend(self._bench_repo.list_cells(bid))

        latency_planned = [c for c in plan.cells if c.stage_kind == "latency"]
        quality_planned = [c for c in plan.cells if c.stage_kind == "quality"]

        if only in {"all", "latency"} and latency_planned:
            self._clip.unload()
            recorded_cells.extend(
                self._execute_latency_cells(
                    bid,
                    latency_planned,
                    config,
                    completed_ids=completed_ids,
                    progress_cb=progress_cb,
                    capture_images=capture_images_by_cell,
                    capture_telemetry=capture_telemetry_by_cell,
                )
            )

        if only in {"all", "quality"} and quality_planned:
            recorded_cells.extend(
                self._execute_quality_cells(
                    bid,
                    quality_planned,
                    out_dir=out_dir,
                    completed_ids=completed_ids,
                    progress_cb=progress_cb,
                )
            )

        vae_df = (
            self._execute_vae_pass(config)
            if only in {"all", "vae"} and config.vae_pass.enabled
            else None
        )
        ablations = (
            self._execute_ablations(config)
            if only in {"all", "ablations"} and config.ablations
            else {}
        )

        csv_paths = export_benchmark_csvs(
            recorded_cells, out_dir, vae_df=vae_df, ablations=ablations
        )
        chart_paths = export_benchmark_charts(recorded_cells, out_dir)
        summary_path = generate_summary_markdown(bid, recorded_cells, out_dir, csv_paths=csv_paths)

        return BenchmarkRunOutcome(
            benchmark_id=bid,
            cells=recorded_cells,
            vae_df=vae_df,
            ablations=ablations,
            csv_paths=csv_paths,
            chart_paths=chart_paths,
            summary_md_path=summary_path,
        )

    def _execute_latency_cells(  # noqa: PLR0913
        self,
        bid: str,
        planned: list[PlannedCell],
        config: BenchmarkMatrixConfig,
        *,
        completed_ids: set[str],
        progress_cb: Callable[[float, str], None] | None,
        capture_images: dict[str, Image.Image] | None,
        capture_telemetry: dict[str, dict[str, float | None]] | None,
    ) -> list[BenchmarkCell]:
        lp = config.latency_pass
        results: list[BenchmarkCell] = []
        total = max(1, len(planned))

        for idx, pcell in enumerate(planned):
            if pcell.cell_id in completed_ids:
                continue
            if progress_cb is not None:
                progress_cb(idx / total, f"Latency {pcell.model_id.value} / {pcell.profile.value}")

            if not pcell.supported:
                cell = self._unsupported_cell(bid, pcell)
                self._save_cell(cell)
                results.append(cell)
                continue

            cell = self._run_single_latency_cell(
                bid,
                pcell,
                warmup=lp.warmup,
                repeats=lp.repeats,
                capture_images=capture_images,
                capture_telemetry=capture_telemetry,
            )
            results.append(cell)
            if lp.cooldown_s > 0 and idx < len(planned) - 1:
                self._sleep(float(lp.cooldown_s))

        self._apply_p0_baselines(results)
        for cell in results:
            self._save_cell(cell)
        return results

    def _run_repeats(
        self,
        engine: Any,
        req: GenerationRequest,
        pcell: PlannedCell,
        *,
        repeats: int,
        capture_images: dict[str, Image.Image] | None,
    ) -> tuple[list[dict[str, Any]], bool, str]:
        pipe_obj = next(iter(engine.torch_modules()), None)
        callbacks = build_pipeline_oom_callbacks(pipe_obj) if pipe_obj is not None else None
        est_mib = self._manager.estimate_vram_mib(pcell.model_id, pcell.profile)

        samples: list[dict[str, Any]] = []
        degraded = False
        status = "ok"

        for r_idx in range(repeats):
            sampler = NvmlSampler(
                backend=self._nvml_backend,
                throttle_clock_drop_pct=self._throttle_clock_drop_pct,
                throttle_temp_c=self._throttle_temp_c,
            )

            def _attempt(
                attempt_req: GenerationRequest,
                _ctx: OomContext,
                s: NvmlSampler = sampler,
            ) -> GenerationResult:
                with (
                    precision_scope(pcell.profile),
                    TelemetryCollector(
                        stage="generate", num_steps=attempt_req.steps, sampler=s
                    ) as tc,
                ):
                    res = engine.generate(attempt_req)
                return res.model_copy(update={"telemetry": tc.snapshot})

            gen_res = run_with_oom_ladder(
                req, _attempt, config=OomLadderConfig(callbacks=callbacks, estimated_mib=est_mib)
            )
            pop_fn = getattr(engine, "pop_images", None)
            imgs = pop_fn() if callable(pop_fn) else []
            if r_idx == 0 and imgs and capture_images is not None:
                capture_images[pcell.cell_id] = imgs[0]

            if gen_res.status == "degraded":
                degraded = True
            elif gen_res.status in {"oom_failed", "error", "unsupported"}:
                status = gen_res.status
                break

            snap = gen_res.telemetry
            if snap is not None:
                samples.append(
                    {
                        "lat": float(
                            snap.latency_ms if snap.latency_ms is not None else snap.wall_ms
                        ),
                        "alloc": float(snap.torch_alloc_peak_mib),
                        "nvml": float(snap.nvml_vram_delta_mib),
                        "clock": snap.sm_clock_mhz_mean,
                        "temp": snap.temp_c_max,
                        "power": snap.power_w_mean,
                        "throttle": bool(snap.throttle_suspected),
                    }
                )
        return samples, degraded, status

    def _run_single_latency_cell(  # noqa: PLR0913
        self,
        bid: str,
        pcell: PlannedCell,
        *,
        warmup: int,
        repeats: int,
        capture_images: dict[str, Image.Image] | None,
        capture_telemetry: dict[str, dict[str, float | None]] | None,
    ) -> BenchmarkCell:
        req = GenerationRequest(
            request_id=f"{bid}-{pcell.cell_id}",
            category=pcell.category,
            model_id=pcell.model_id,
            profile=pcell.profile,
            prompt=pcell.prompt_text,
            imagenet_class=pcell.imagenet_class,
            truncation=pcell.truncation,
            seed=pcell.seed,
            steps=pcell.steps,
            cfg=pcell.cfg,
            scheduler=pcell.scheduler,
            width=pcell.resolution,
            height=pcell.resolution,
            num_images=pcell.batch_size,
        )

        samples: list[dict[str, Any]] = []
        degraded = False
        status = "ok"
        try:
            with self._manager.lease(pcell.model_id, pcell.profile) as engine:
                for _ in range(warmup):
                    with precision_scope(pcell.profile):
                        _ = engine.generate(req)
                    pop_fn = getattr(engine, "pop_images", None)
                    if callable(pop_fn):
                        pop_fn()

                samples, degraded, status = self._run_repeats(
                    engine, req, pcell, repeats=repeats, capture_images=capture_images
                )
        except Exception as exc:
            self._log.error("latency_cell_failed", cell_id=pcell.cell_id, error=str(exc))
            status = "error"

        if degraded and status == "ok":
            status = "degraded"

        latencies = [s["lat"] for s in samples]
        alloc_peaks = [s["alloc"] for s in samples]
        nvml_deltas = [s["nvml"] for s in samples]
        clocks = [float(s["clock"]) for s in samples if s["clock"] is not None]
        temps = [float(s["temp"]) for s in samples if s["temp"] is not None]
        powers = [float(s["power"]) for s in samples if s["power"] is not None]
        throttled = _detect_throttle(
            clocks,
            temps,
            [bool(s["throttle"]) for s in samples],
            drop_pct_limit=self._throttle_clock_drop_pct,
            temp_limit=self._throttle_temp_c,
        )

        if capture_telemetry is not None:
            capture_telemetry[pcell.cell_id] = {
                "sm_clock_mhz_mean": round(mean(clocks), 1) if clocks else None,
                "temp_c_max": round(max(temps), 1) if temps else None,
                "power_w_mean": round(mean(powers), 1) if powers else None,
            }

        med_ms = round(float(np.median(latencies)), 3) if latencies else None
        iqr_ms = (
            round(
                float(
                    np.percentile(latencies, IQR_HIGH_PCT) - np.percentile(latencies, IQR_LOW_PCT)
                ),
                3,
            )
            if latencies
            else None
        )
        return BenchmarkCell(
            benchmark_id=bid,
            cell_id=pcell.cell_id,
            category=pcell.category,
            model_id=pcell.model_id,
            profile=pcell.profile,
            prompt_id=pcell.prompt_id,
            seed=pcell.seed,
            steps=pcell.steps,
            cfg=pcell.cfg,
            resolution=pcell.resolution,
            batch_size=pcell.batch_size,
            status=status,  # type: ignore[arg-type]
            latencies_ms=[round(x, 3) for x in latencies],
            latency_median_ms=med_ms,
            latency_iqr_ms=iqr_ms,
            peak_torch_alloc_mib=round(max(alloc_peaks), 2) if alloc_peaks else None,
            peak_nvml_delta_mib=round(max(nvml_deltas), 2) if nvml_deltas else None,
            speedup_vs_p0=None,
            vram_delta_vs_p0_mib=None,
            proxies={},
            image_path=None,
            throttle_suspected=throttled,
            degraded=degraded,
        )

    def _apply_p0_baselines(self, cells: list[BenchmarkCell]) -> None:
        groups: dict[tuple[ModelId, str, int, int], list[BenchmarkCell]] = defaultdict(list)
        for cell in cells:
            groups[(cell.model_id, cell.prompt_id, cell.resolution, cell.batch_size)].append(cell)

        for grp in groups.values():
            p0 = next(
                (
                    c
                    for c in grp
                    if c.profile == ProfileId.P0
                    and c.status == "ok"
                    and not c.degraded
                    and c.latency_median_ms
                ),
                None,
            )
            if p0 is None or p0.latency_median_ms is None:
                continue
            for idx, cell in enumerate(grp):
                if cell.status != "ok" or cell.degraded or not cell.latency_median_ms:
                    continue
                speedup = round(p0.latency_median_ms / cell.latency_median_ms, 3)
                vram_delta = (
                    round((cell.peak_torch_alloc_mib or 0.0) - (p0.peak_torch_alloc_mib or 0.0), 2)
                    if cell.peak_torch_alloc_mib is not None and p0.peak_torch_alloc_mib is not None
                    else None
                )
                updated = cell.model_copy(
                    update={"speedup_vs_p0": speedup, "vram_delta_vs_p0_mib": vram_delta}
                )
                cells[cells.index(cell)] = updated
                grp[idx] = updated

    def _execute_quality_cells(
        self,
        bid: str,
        planned: list[PlannedCell],
        *,
        out_dir: Path,
        completed_ids: set[str],
        progress_cb: Callable[[float, str], None] | None,
    ) -> list[BenchmarkCell]:
        results: list[BenchmarkCell] = []
        total = max(1, len(planned))
        for idx, pcell in enumerate(planned):
            if pcell.cell_id in completed_ids:
                continue
            if progress_cb is not None:
                progress_cb(idx / total, f"Quality {pcell.model_id.value} / {pcell.category.value}")
            if not pcell.supported:
                cell = self._unsupported_cell(bid, pcell)
                self._save_cell(cell)
                results.append(cell)
                continue
            cell = self._run_single_quality_cell(bid, pcell, out_dir=out_dir)
            self._save_cell(cell)
            results.append(cell)
        return results

    def _run_single_quality_cell(
        self, bid: str, pcell: PlannedCell, *, out_dir: Path
    ) -> BenchmarkCell:
        req = GenerationRequest(
            request_id=f"{bid}-{pcell.cell_id}",
            category=pcell.category,
            model_id=pcell.model_id,
            profile=pcell.profile,
            prompt=pcell.prompt_text,
            imagenet_class=pcell.imagenet_class,
            truncation=pcell.truncation,
            seed=pcell.seed,
            steps=pcell.steps,
            cfg=pcell.cfg,
            scheduler=pcell.scheduler,
            width=pcell.resolution,
            height=pcell.resolution,
            num_images=1,
        )
        img_path: str | None = None
        proxies: dict[str, float] = {}
        lat_ms: float | None = None
        torch_peak: float | None = None
        nvml_delta: float | None = None
        status = "ok"
        degraded = False
        try:
            with (
                self._manager.lease(pcell.model_id, pcell.profile) as engine,
                precision_scope(pcell.profile),
                TelemetryCollector(stage="generate", num_steps=pcell.steps) as tc,
            ):
                gen_res = engine.generate(req)
                pop_fn = getattr(engine, "pop_images", None)
                imgs = pop_fn() if callable(pop_fn) else []
            snap = tc.snapshot
            if gen_res.status == "degraded":
                degraded = True
                status = "degraded"
            if imgs:
                saved = save_run_images(imgs, req, out_dir / "artifacts", req.request_id)
                img_path = str(saved[0].path)
                proxies["sharpness_lapvar"] = round(laplacian_variance(imgs[0]), 3)
                proxies["color_entropy"] = round(color_entropy(imgs[0]), 4)
                if pcell.prompt_text:
                    proxies["clip_score"] = round(
                        self._clip.clip_text_image_score(imgs[0], pcell.prompt_text), 4
                    )
            if snap is not None:
                lat_ms = round(snap.latency_ms if snap.latency_ms is not None else snap.wall_ms, 3)
                torch_peak = round(snap.torch_alloc_peak_mib, 2)
                nvml_delta = round(snap.nvml_vram_delta_mib, 2)
        except Exception as exc:
            self._log.error("quality_cell_failed", cell_id=pcell.cell_id, error=str(exc))
            status = "error"

        return BenchmarkCell(
            benchmark_id=bid,
            cell_id=pcell.cell_id,
            category=pcell.category,
            model_id=pcell.model_id,
            profile=pcell.profile,
            prompt_id=pcell.prompt_id,
            seed=pcell.seed,
            steps=pcell.steps,
            cfg=pcell.cfg,
            resolution=pcell.resolution,
            batch_size=pcell.batch_size,
            status=status,  # type: ignore[arg-type]
            latencies_ms=[lat_ms] if lat_ms is not None else [],
            latency_median_ms=lat_ms,
            latency_iqr_ms=0.0 if lat_ms is not None else None,
            peak_torch_alloc_mib=torch_peak,
            peak_nvml_delta_mib=nvml_delta,
            speedup_vs_p0=None,
            vram_delta_vs_p0_mib=None,
            proxies=proxies,
            image_path=img_path,
            throttle_suspected=False,
            degraded=degraded,
        )

    def _execute_vae_pass(self, config: BenchmarkMatrixConfig) -> pd.DataFrame:
        vp = config.vae_pass
        rows: list[dict[str, float]] = []
        with (
            self._manager.lease(ModelId.VAE_SD15, ProfileId.P2) as engine,
            precision_scope(ProfileId.P2),
        ):
            for sigma in vp.noise_sigmas:
                psnrs: list[float] = []
                ssims: list[float] = []
                for idx in range(vp.images):
                    src = _synthetic_vae_image(seed=42 + idx, size=config.resolution)
                    z = engine.encode_latent(src, use_mean=True, seed=42 + idx)
                    z_n = inject_gaussian_noise(z, sigma, seed=42 + idx)
                    dec, _ = engine.decode_latent(z_n)
                    psnrs.append(compute_psnr(src, dec))
                    ssims.append(compute_ssim(src, dec))
                rows.append(
                    {
                        "sigma": float(sigma),
                        "psnr_db": round(float(np.mean(psnrs)), 3),
                        "ssim": round(float(np.mean(ssims)), 4),
                    }
                )
        return pd.DataFrame(rows)

    def _execute_ablations(self, config: BenchmarkMatrixConfig) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        ab = config.ablations
        seed = config.seeds[0] if config.seeds else 42
        if "cfg_sweep" in ab:
            out["cfg_sweep_metrics"] = self._ablate_cfg(ab["cfg_sweep"], config.resolution, seed)
        if "scheduler_cmp" in ab:
            out["scheduler_comparison"] = self._ablate_scheduler(
                ab["scheduler_cmp"], config.resolution, seed
            )
        if "truncation_sweep" in ab:
            out["truncation_diversity_fidelity"] = self._ablate_truncation(
                ab["truncation_sweep"], seed
            )
        if "step_sweep_turbo" in ab:
            out["step_sweep_turbo"] = self._ablate_turbo_steps(
                ab["step_sweep_turbo"], config.resolution, seed
            )
        return out

    def _ablate_cfg(self, spec: dict[str, Any], resolution: int, seed: int) -> pd.DataFrame:
        cat = Category(spec.get("category", Category.WILDLIFE_LANDSCAPE.value))
        prompts = _prompt_entries(self._categories.get(cat, {}), 1)
        prompt = prompts[0][1] if prompts else "tiger in tall grass"
        rows = []
        with (
            self._manager.lease(ModelId.SD15, ProfileId.P2) as engine,
            precision_scope(ProfileId.P2),
        ):
            for val in spec.get("values", [1.0, 7.5]):
                req = GenerationRequest(
                    request_id=f"ab-cfg-{val}",
                    category=cat,
                    model_id=ModelId.SD15,
                    profile=ProfileId.P2,
                    prompt=prompt,
                    seed=seed,
                    steps=20,
                    cfg=float(val),
                    width=resolution,
                    height=resolution,
                )
                _ = engine.generate(req)
                imgs = engine.pop_images()
                if imgs:
                    rows.append(
                        {
                            "cfg": float(val),
                            "sharpness_lapvar": round(laplacian_variance(imgs[0]), 2),
                            "clip_score": round(
                                self._clip.clip_text_image_score(imgs[0], prompt), 4
                            ),
                        }
                    )
        return pd.DataFrame(rows)

    def _ablate_scheduler(self, spec: dict[str, Any], resolution: int, seed: int) -> pd.DataFrame:
        rows = []
        with (
            self._manager.lease(ModelId.SD15, ProfileId.P2) as engine,
            precision_scope(ProfileId.P2),
        ):
            for sched_str in spec.get("schedulers", ["ddim", "dpmpp_2m"]):
                for st in spec.get("steps", [10, 20]):
                    req = GenerationRequest(
                        request_id=f"ab-sch-{sched_str}-{st}",
                        category=Category.ARCHITECTURE,
                        model_id=ModelId.SD15,
                        profile=ProfileId.P2,
                        prompt="modern marble atrium",
                        seed=seed,
                        steps=int(st),
                        scheduler=SchedulerId(sched_str),
                        width=resolution,
                        height=resolution,
                    )
                    with TelemetryCollector(stage="generate", num_steps=int(st)) as tc:
                        _ = engine.generate(req)
                    imgs = engine.pop_images()
                    snap = tc.snapshot
                    rows.append(
                        {
                            "scheduler": sched_str,
                            "steps": int(st),
                            "latency_ms": round(snap.wall_ms, 2) if snap else None,
                            "sharpness_lapvar": (
                                round(laplacian_variance(imgs[0]), 2) if imgs else None
                            ),
                        }
                    )
        return pd.DataFrame(rows)

    def _ablate_truncation(self, spec: dict[str, Any], seed: int) -> pd.DataFrame:
        psi_list = [float(x) for x in spec.get("psi", [0.2, 0.6, 1.0])]
        n_samp = int(spec.get("samples_per_psi", 4))
        c_vec = torch.from_numpy(one_hot_from_int(292, batch_size=1))
        rows = []
        with (
            self._manager.lease(ModelId.BIGGAN_DEEP_256, ProfileId.P1) as engine,
            precision_scope(ProfileId.P1),
        ):
            for psi in psi_list:
                imgs = []
                for i in range(n_samp):
                    _, base_z = plan_truncation_sweep(psi, psi, 2, seed=seed + i)
                    out_imgs, _ = engine.generate_from_vectors(
                        torch.from_numpy(base_z * psi), c_vec, psi
                    )
                    imgs.append(out_imgs[0])
                rows.append(
                    {
                        "psi": psi,
                        "diversity_clip_dist": round(self._clip.clip_embedding_diversity(imgs), 4),
                        "sharpness_lapvar": round(laplacian_variance(imgs[0]), 2),
                    }
                )
        return pd.DataFrame(rows)

    def _ablate_turbo_steps(self, spec: dict[str, Any], resolution: int, seed: int) -> pd.DataFrame:
        rows = []
        with (
            self._manager.lease(ModelId.SDXL_TURBO, ProfileId.P3) as engine,
            precision_scope(ProfileId.P3),
        ):
            for st in spec.get("steps", [1, 2, 4]):
                req = GenerationRequest(
                    request_id=f"ab-turbo-{st}",
                    category=Category.PORTRAIT,
                    model_id=ModelId.SDXL_TURBO,
                    profile=ProfileId.P3,
                    prompt="studio portrait of an elderly fisherman",
                    seed=seed,
                    steps=int(st),
                    cfg=0.0,
                    width=resolution,
                    height=resolution,
                )
                with TelemetryCollector(stage="generate", num_steps=int(st)) as tc:
                    _ = engine.generate(req)
                imgs = engine.pop_images()
                snap = tc.snapshot
                rows.append(
                    {
                        "steps": int(st),
                        "wall_ms": round(snap.wall_ms, 2) if snap else None,
                        "sharpness_lapvar": (
                            round(laplacian_variance(imgs[0]), 2) if imgs else None
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def _unsupported_cell(self, bid: str, pcell: PlannedCell) -> BenchmarkCell:
        return BenchmarkCell(
            benchmark_id=bid,
            cell_id=pcell.cell_id,
            category=pcell.category,
            model_id=pcell.model_id,
            profile=pcell.profile,
            prompt_id=pcell.prompt_id,
            seed=pcell.seed,
            steps=pcell.steps,
            cfg=pcell.cfg,
            resolution=pcell.resolution,
            batch_size=pcell.batch_size,
            status="unsupported",
            latencies_ms=[],
            latency_median_ms=None,
            latency_iqr_ms=None,
            peak_torch_alloc_mib=None,
            peak_nvml_delta_mib=None,
            speedup_vs_p0=None,
            vram_delta_vs_p0_mib=None,
            proxies={},
            image_path=None,
            throttle_suspected=False,
            degraded=False,
        )

    def _save_cell(self, cell: BenchmarkCell) -> None:
        self._bench_repo.save_cell(cell)
        self._jsonl.append_benchmark_cell(cell)


class OptimizationService:
    """Tab 4 service delegating execution to the shared BenchmarkRunner."""

    def __init__(self, runner: BenchmarkRunner, artifacts_dir: Path) -> None:
        self._runner = runner
        self._export_dir = Path(artifacts_dir) / "lab_exports"
        self._export_dir.mkdir(parents=True, exist_ok=True)

    def run_matrix(  # noqa: PLR0913
        self,
        *,
        model_id: ModelId,
        profiles: list[ProfileId],
        category: Category,
        prompt: str,
        steps: int,
        resolution: int,
        batch_size: int,
        warmup: int = 2,
        repeats: int = 5,
        cooldown_s: int = 20,
        seed: int = 42,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> LabRunOutcome:
        """Run Tab 4 optimization comparison via BenchmarkRunner with SSIM parity."""
        cfg = BenchmarkMatrixConfig(
            name=f"lab_{model_id.value}",
            seeds=[seed],
            prompts_per_category=1,
            resolution=resolution,
            batch_size=batch_size,
            quality_pass=QualityPassConfig(
                enabled=False, models=[model_id], profiles={model_id: profiles}
            ),
            latency_pass=LatencyPassConfig(
                enabled=True,
                category=category,
                models=[model_id],
                profiles={model_id: profiles},
                warmup=warmup,
                repeats=repeats,
                cooldown_s=cooldown_s,
                steps={model_id: steps},
            ),
            output_dir=str(self._export_dir / f"run_{uuid.uuid4().hex[:8]}"),
        )
        orig_cat = self._runner._categories.get(category, {})
        patched_cat = dict(orig_cat)
        patched_cat["prompts"] = [{"id": "lab_prompt", "text": prompt}]
        self._runner._categories[category] = patched_cat

        images_by_cell: dict[str, Image.Image] = {}
        tel_by_cell: dict[str, dict[str, float | None]] = {}
        try:
            outcome = self._runner.run(
                cfg,
                only="latency",
                output_dir=Path(cfg.output_dir),
                progress_cb=progress_cb,
                capture_images_by_cell=images_by_cell,
                capture_telemetry_by_cell=tel_by_cell,
            )
        finally:
            if orig_cat:
                self._runner._categories[category] = orig_cat

        rows: list[dict[str, object]] = []
        for cell in outcome.cells:
            extra = tel_by_cell.get(cell.cell_id, {})
            it_s = (
                round(cell.steps / (cell.latency_median_ms / 1000.0), 2)
                if cell.latency_median_ms and cell.latency_median_ms > 0
                else None
            )
            rows.append(
                {
                    "profile": cell.profile.value,
                    "status": cell.status,
                    "median_ms": cell.latency_median_ms,
                    "iqr_ms": cell.latency_iqr_ms,
                    "it_per_s": it_s,
                    "torch_alloc_mib": cell.peak_torch_alloc_mib,
                    "nvml_delta_mib": cell.peak_nvml_delta_mib,
                    "speedup_vs_p0": None if cell.degraded else cell.speedup_vs_p0,
                    "vram_delta_mib": cell.vram_delta_vs_p0_mib,
                    "sm_clock_mhz": extra.get("sm_clock_mhz_mean"),
                    "temp_c": extra.get("temp_c_max"),
                    "power_w": extra.get("power_w_mean"),
                    "throttle": cell.throttle_suspected,
                }
            )
        df = pd.DataFrame(rows)
        lat_fig = build_latency_bar_figure(outcome.cells)
        vram_fig = build_vram_bar_figure(outcome.cells)
        spd_fig = build_speedup_bar_figure(outcome.cells)

        p0_cell = next(
            (c for c in outcome.cells if c.profile == ProfileId.P0 and c.cell_id in images_by_cell),
            None,
        )
        ref_cell = p0_cell or next((c for c in outcome.cells if c.cell_id in images_by_cell), None)
        ref_img = images_by_cell[ref_cell.cell_id] if ref_cell is not None else None
        ref_label = ref_cell.profile.value if ref_cell is not None else "n/a"

        parity_gallery: list[tuple[Image.Image, str]] = []
        parity_rows: list[dict[str, object]] = []
        for cell in outcome.cells:
            img = images_by_cell.get(cell.cell_id)
            if img is None or ref_img is None:
                continue
            ssim_val = round(compute_ssim(ref_img, img), 4)
            parity_gallery.append(
                (img, f"{cell.profile.value} | SSIM vs {ref_label}={ssim_val:.4f}")
            )
            parity_rows.append(
                {"profile": cell.profile.value, "reference": ref_label, "ssim": ssim_val}
            )
        parity_df = pd.DataFrame(parity_rows)

        run_tag = uuid.uuid4().hex[:8]
        csv_path = export_lab_csv(df, self._export_dir / f"lab_{model_id.value}_{run_tag}.csv")
        chart_path = Path(outcome.chart_paths.get("latency_by_profile", csv_path))
        md_path = self._export_dir / f"lab_{model_id.value}_{run_tag}.md"
        md_text, _ = export_lab_markdown(df, model_id.value, out_path=md_path)

        return LabRunOutcome(
            table=df,
            latency_fig=lat_fig,
            vram_fig=vram_fig,
            speedup_fig=spd_fig,
            parity_gallery=parity_gallery,
            parity_df=parity_df,
            csv_path=csv_path,
            chart_path=chart_path,
            markdown_snippet=md_text,
            markdown_path=md_path,
        )
