"""Report bundle service orchestrating SQLite queries and bundle export."""

from __future__ import annotations

from pathlib import Path

from imagegen.contracts import ReportBundleManifest
from imagegen.exporters.bundle import export_report_bundle
from imagegen.services.audit import AuditService
from imagegen.storage import BenchRepo, RunRepo, TelemetryRepo


class ReportService:
    """Exports full reproducible Markdown, CSV, chart, contact-sheet, and zip bundles."""

    def __init__(
        self,
        *,
        run_repo: RunRepo,
        telemetry_repo: TelemetryRepo,
        bench_repo: BenchRepo,
        audit_service: AuditService,
        results_dir: Path = Path("docs/results"),
    ) -> None:
        self._run_repo = run_repo
        self._telemetry_repo = telemetry_repo
        self._bench_repo = bench_repo
        self._audit_service = audit_service
        self._results_dir = results_dir

    def export_bundle(
        self,
        *,
        benchmark_id: str | None = None,
        run_limit: int = 500,
    ) -> ReportBundleManifest:
        """Collect all runs, telemetry, defect audits, and benchmark cells into a zip bundle."""
        runs = self._run_repo.list_runs(limit=run_limit)
        telemetry_by_run = {r.run_id: self._telemetry_repo.list_for_run(r.run_id) for r in runs}
        audits = self._audit_service.list_audits_with_tags()
        limitations_text = self._audit_service.generate_limitations_paragraph()

        resolved_bench_id = benchmark_id
        if resolved_bench_id is None:
            ids = self._bench_repo.list_benchmark_ids()
            resolved_bench_id = ids[0] if ids else None
        benchmark_cells = (
            self._bench_repo.list_cells(resolved_bench_id) if resolved_bench_id else []
        )

        charts_hint = self._results_dir / resolved_bench_id if resolved_bench_id else None
        return export_report_bundle(
            runs=runs,
            telemetry_by_run=telemetry_by_run,
            audits_with_tags=audits,
            benchmark_cells=benchmark_cells,
            limitations_text=limitations_text,
            output_root=self._results_dir,
            benchmark_id=resolved_bench_id,
            existing_charts_dir=charts_hint,
        )
