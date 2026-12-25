"""Thin application entrypoint: build services -> build_app -> launch."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from imagegen.logging_setup import configure_logging
from imagegen.manager import ModelManager, build_default_loaders, build_vram_estimates
from imagegen.metrics import ClipScorer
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
    load_profiles,
    load_settings,
)
from imagegen.storage import AuditRepo, BenchRepo, Database, JsonlMirror, RunRepo, TelemetryRepo
from imagegen.ui.app import build_app
from imagegen.ui.theme import WORKBENCH_CSS, WORKBENCH_THEME


def create_services(
    *,
    settings_path: Path = Path("configs/settings.yaml"),
) -> WorkbenchServices:
    """Wire settings, SQLite storage, ModelManager, and services."""
    settings = load_settings(settings_path)
    os.environ.setdefault("HF_HOME", str(settings.paths.hf_home))

    models_registry = load_models_registry(Path("configs/models.yaml"))
    profiles = load_profiles(Path("configs/profiles.yaml"))
    categories = load_categories(Path("configs/categories.yaml"))

    db = Database(settings.paths.db_path)
    db.migrate()
    run_repo = RunRepo(db)
    tel_repo = TelemetryRepo(db)
    audit_repo = AuditRepo(db)
    bench_repo = BenchRepo(db)
    jsonl_mirror = JsonlMirror(settings.paths.artifacts_dir / "logs")
    thresholds = load_metric_thresholds(Path("configs/metric_thresholds.yaml"))
    taxonomy = load_defect_taxonomy(Path("configs/defect_taxonomy.yaml"))

    loaders = build_default_loaders(
        settings,
        models_registry,
        profiles,
        offline_fn=lambda: settings.offline,
    )
    manager = ModelManager(
        loaders=loaders,
        vram_estimates=build_vram_estimates(models_registry),
        safety_margin_mib=settings.vram.safety_margin_mib,
        leak_tolerance_mib=settings.vram.leak_tolerance_mib,
    )
    synthesis = SynthesisService(
        manager=manager,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=jsonl_mirror,
        artifacts_dir=settings.paths.artifacts_dir,
    )
    clip_cfg = models_registry.aux_models.get("clip", {})
    clip_scorer = ClipScorer(
        repo_id=str(clip_cfg.get("repo", "openai/clip-vit-base-patch32")),
        hf_home=settings.paths.hf_home,
        offline=settings.offline,
        min_headroom_mib=float(clip_cfg.get("min_headroom_mib", 1024.0)),
    )
    arena = ArenaService(
        manager=manager,
        synthesis=synthesis,
        clip_scorer=clip_scorer,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=jsonl_mirror,
        artifacts_dir=settings.paths.artifacts_dir,
        categories=categories,
        models_registry=models_registry,
    )
    latent = LatentService(
        manager=manager,
        clip_scorer=clip_scorer,
        models_registry=models_registry,
    )
    runner = BenchmarkRunner(
        manager=manager,
        clip_scorer=clip_scorer,
        bench_repo=bench_repo,
        jsonl_mirror=jsonl_mirror,
        categories=categories,
        models_registry=models_registry,
        artifacts_dir=settings.paths.artifacts_dir,
        throttle_clock_drop_pct=settings.vram.throttle_clock_drop_pct,
        throttle_temp_c=settings.vram.throttle_temp_c,
    )
    optimization = OptimizationService(runner=runner, artifacts_dir=settings.paths.artifacts_dir)
    audit = AuditService(
        run_repo=run_repo,
        audit_repo=audit_repo,
        thresholds=thresholds,
        taxonomy=taxonomy,
        categories=categories,
        clip_scorer=clip_scorer,
    )
    history = HistoryService(
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        audit_repo=audit_repo,
        synthesis=synthesis,
        thresholds=thresholds,
    )
    report = ReportService(
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        bench_repo=bench_repo,
        audit_service=audit,
        results_dir=settings.paths.results_dir,
    )
    return WorkbenchServices(
        settings=settings,
        models_registry=models_registry,
        categories=categories,
        manager=manager,
        synthesis=synthesis,
        arena=arena,
        latent=latent,
        optimization=optimization,
        audit=audit,
        history=history,
        report=report,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI launch flags while preserving local default behavior."""
    parser = argparse.ArgumentParser(description="Launch ImageGen Workbench (Gradio 6).")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link (useful on Google Colab).",
    )
    parser.add_argument(
        "--server-name",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind the Gradio server.",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=7860,
        help="TCP port for the Gradio server.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build workbench and launch Gradio 6 server."""
    args = parse_args(argv)
    configure_logging()
    services = create_services()
    demo = build_app(services)
    demo.launch(
        share=args.share,
        server_name=args.server_name,
        server_port=args.server_port,
        theme=WORKBENCH_THEME,
        css=WORKBENCH_CSS,
    )


if __name__ == "__main__":
    main()
