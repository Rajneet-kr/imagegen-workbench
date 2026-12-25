"""Reproducible CLI benchmark matrix runner (SDD Section 6)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from imagegen.logging_setup import configure_logging
from imagegen.manager import ModelManager, build_default_loaders, build_vram_estimates
from imagegen.metrics import ClipScorer
from imagegen.services import BenchmarkRunner
from imagegen.settings import (
    AppSettings,
    load_benchmark_matrix,
    load_categories,
    load_models_registry,
    load_profiles,
    load_settings,
)
from imagegen.storage import BenchRepo, Database, JsonlMirror
from imagegen.telemetry import NvmlSampler

MIN_FREE_VRAM_MIB = 6144.0
EST_SEC_PER_CELL = 12.0


def _capture_env_dict(hf_home: Path) -> dict[str, Any]:
    sampler = NvmlSampler()
    sample = sampler.current_sample()
    driver, gpu_name = sampler.driver_and_gpu()
    return {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "hf_home": str(hf_home),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": str(torch.version.cuda or "cpu"),
        "driver_version": driver,
        "gpu_name": gpu_name,
        "nvml_free_mib": round(sample.free_mib, 2) if sample is not None else None,
        "nvml_total_mib": round(sample.total_mib, 2) if sample is not None else None,
    }


def _build_runner(settings: AppSettings) -> BenchmarkRunner:
    registry = load_models_registry(Path("configs/models.yaml"))
    profiles = load_profiles(Path("configs/profiles.yaml"))
    categories = load_categories(Path("configs/categories.yaml"))

    db = Database(settings.paths.db_path)
    db.migrate()
    bench_repo = BenchRepo(db)
    jsonl_mirror = JsonlMirror(settings.paths.artifacts_dir / "logs")

    loaders = build_default_loaders(settings, registry, profiles)
    manager = ModelManager(
        loaders=loaders,
        vram_estimates=build_vram_estimates(registry),
        safety_margin_mib=settings.vram.safety_margin_mib,
        leak_tolerance_mib=settings.vram.leak_tolerance_mib,
    )
    clip_cfg = registry.aux_models.get("clip", {})
    clip_scorer = ClipScorer(
        repo_id=str(clip_cfg.get("repo", "openai/clip-vit-base-patch32")),
        hf_home=settings.paths.hf_home,
        offline=settings.offline,
        min_headroom_mib=float(clip_cfg.get("min_headroom_mib", 1024.0)),
    )
    return BenchmarkRunner(
        manager=manager,
        clip_scorer=clip_scorer,
        bench_repo=bench_repo,
        jsonl_mirror=jsonl_mirror,
        categories=categories,
        models_registry=registry,
        artifacts_dir=settings.paths.artifacts_dir,
        throttle_clock_drop_pct=settings.vram.throttle_clock_drop_pct,
        throttle_temp_c=settings.vram.throttle_temp_c,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse CLI args, check VRAM/CUDA preflight, and run or dry-run the matrix."""
    parser = argparse.ArgumentParser(description="Run reproducible imagegen benchmark matrix.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark_matrix.yaml"),
        help="Path to benchmark_matrix.yaml",
    )
    parser.add_argument(
        "--only",
        choices=["all", "latency", "quality", "vae", "ablations"],
        default="all",
        help="Run only one benchmark pass",
    )
    parser.add_argument("--resume", type=str, default=None, help="Resume existing benchmark_id")
    parser.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE=1")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without GPU")
    parser.add_argument("--force", action="store_true", help="Ignore < 6 GB free VRAM preflight")
    args = parser.parse_args(argv)

    configure_logging()
    settings = load_settings(Path("configs/settings.yaml"))
    if args.offline:
        settings.offline = True
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(settings.paths.hf_home))

    matrix_cfg = load_benchmark_matrix(args.config)
    runner = _build_runner(settings)
    bid = args.resume or matrix_cfg.name
    plan = runner.plan(matrix_cfg, benchmark_id=bid, only=args.only)

    if args.dry_run:
        est_min = (plan.runnable_count * EST_SEC_PER_CELL) / 60.0
        print(f"=== DRY-RUN PLAN: {plan.benchmark_id} (only={args.only}) ===")
        print(
            f"Runnable cells: {plan.runnable_count} | Unsupported cells: {plan.unsupported_count} "
            f"| Model/profile swaps: {plan.estimated_model_swaps} | Est. time: ~{est_min:.1f} min"
        )
        for cell in plan.cells:
            tag = "RUN " if cell.supported else "UNSUP"
            reason = f" ({cell.unsupported_reason})" if cell.unsupported_reason else ""
            print(
                f"  [{tag}] {cell.stage_kind:7s} | {cell.model_id.value:15s} | "
                f"{cell.profile.value:3s} | {cell.category.value:18s} | "
                f"{cell.resolution}px s={cell.seed} id={cell.cell_id}{reason}"
            )
        return 0

    env_info = _capture_env_dict(settings.paths.hf_home)
    if not env_info["cuda_available"]:
        print("ERROR: CUDA is not available. Use --dry-run to inspect plan without GPU.")
        return 1

    free_mib = env_info["nvml_free_mib"]
    if not args.force and free_mib is not None and free_mib < MIN_FREE_VRAM_MIB:
        print(
            f"ERROR: Free VRAM ({free_mib:.1f} MiB) < {MIN_FREE_VRAM_MIB:.0f} MiB. "
            "Close GPU consumers or pass --force."
        )
        return 1

    out_dir = Path(matrix_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "env.json").write_text(json.dumps(env_info, indent=2) + "\n", encoding="utf-8")
    (out_dir / "config_snapshot.yaml").write_text(
        args.config.read_text(encoding="utf-8"), encoding="utf-8"
    )

    outcome = runner.run(
        matrix_cfg,
        benchmark_id=bid,
        only=args.only,
        resume=bool(args.resume),
        output_dir=out_dir,
    )
    print(f"Benchmark '{outcome.benchmark_id}' finished: {len(outcome.cells)} cells recorded.")
    print(f"Summary: {outcome.summary_md_path}")
    for name, path in sorted(outcome.csv_paths.items()):
        print(f"  CSV   [{name}]: {path}")
    for name, path in sorted(outcome.chart_paths.items()):
        print(f"  CHART [{name}]: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
