"""SQLite repository classes for runs, telemetry, defect audits, and benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

from imagegen.contracts import (
    BenchmarkCell,
    Category,
    DefectAuditRecord,
    GenerationResult,
    ModelId,
    ProfileId,
    TelemetrySnapshot,
)
from imagegen.storage.artifacts import SavedImage
from imagegen.storage.db import Database


@dataclass(frozen=True)
class RunFilter:
    """Optional filter criteria for RunRepo.list_runs."""

    category: Category | None = None
    model_id: ModelId | None = None
    profile: ProfileId | None = None
    status: str | None = None
    defect_code: str | None = None
    seed: int | None = None
    date_from: str | None = None
    date_to: str | None = None


class RunRepo:
    """Persistence and filtering for GenerationResult and associated SavedImage rows."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def save_run(
        self,
        result: GenerationResult,
        saved_images: list[SavedImage] | None = None,
    ) -> None:
        """Insert or replace a run, its images, and its proxy values."""
        req = result.request
        imagenet_str = str(req.imagenet_class) if req.imagenet_class is not None else None
        degradations_json = json.dumps(result.degradations)

        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                  run_id, created_at, category, model_id, profile, status,
                  seed, steps, cfg, scheduler, truncation, width, height,
                  prompt, imagenet_class, prompt_hash, request_json, result_json,
                  degradations, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.created_at.isoformat(),
                    req.category.value,
                    req.model_id.value,
                    req.profile.value,
                    result.status,
                    req.seed,
                    result.effective_steps,
                    req.cfg,
                    req.scheduler.value,
                    req.truncation,
                    result.effective_width,
                    result.effective_height,
                    req.prompt,
                    imagenet_str,
                    result.prompt_hash,
                    req.model_dump_json(),
                    result.model_dump_json(),
                    degradations_json,
                    result.error,
                ),
            )
            if saved_images:
                for img in saved_images:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO images (
                          image_id, run_id, idx, path, sha256, width, height
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            img.image_id,
                            img.run_id,
                            img.idx,
                            str(img.path),
                            img.sha256,
                            img.width,
                            img.height,
                        ),
                    )
                    for proxy_name, proxy_val in result.proxies.items():
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO proxies (run_id, image_id, name, value)
                            VALUES (?, ?, ?, ?)
                            """,
                            (result.run_id, img.image_id, proxy_name, float(proxy_val)),
                        )

    def get_run(self, run_id: str) -> GenerationResult | None:
        """Fetch a single GenerationResult by run_id."""
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT result_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return GenerationResult.model_validate_json(row["result_json"])

    def list_runs(
        self,
        filters: RunFilter | None = None,
        *,
        limit: int = 100,
    ) -> list[GenerationResult]:
        """List runs matching optional filters, newest first."""
        f = filters if filters is not None else RunFilter()
        cat_val = f.category.value if f.category is not None else None
        mod_val = f.model_id.value if f.model_id is not None else None
        prof_val = f.profile.value if f.profile is not None else None

        with self._db.connection() as conn:
            rows = conn.execute(
                """
                SELECT r.result_json
                FROM runs r
                WHERE (? IS NULL OR r.category = ?)
                  AND (? IS NULL OR r.model_id = ?)
                  AND (? IS NULL OR r.profile = ?)
                  AND (? IS NULL OR r.status = ?)
                  AND (? IS NULL OR r.seed = ?)
                  AND (? IS NULL OR r.created_at >= ?)
                  AND (? IS NULL OR r.created_at <= ?)
                  AND (
                    ? IS NULL
                    OR EXISTS (
                      SELECT 1
                      FROM defect_audits a
                      JOIN defect_tags t ON t.audit_id = a.audit_id
                      WHERE a.run_id = r.run_id AND t.code = ?
                    )
                  )
                ORDER BY r.created_at DESC
                LIMIT ?
                """,
                (
                    cat_val,
                    cat_val,
                    mod_val,
                    mod_val,
                    prof_val,
                    prof_val,
                    f.status,
                    f.status,
                    f.seed,
                    f.seed,
                    f.date_from,
                    f.date_from,
                    f.date_to,
                    f.date_to,
                    f.defect_code,
                    f.defect_code,
                    limit,
                ),
            ).fetchall()
        return [GenerationResult.model_validate_json(r["result_json"]) for r in rows]

    def list_images(self, run_id: str) -> list[dict[str, object]]:
        """Return image rows for a given run_id ordered by idx."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM images WHERE run_id = ? ORDER BY idx ASC",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]


class TelemetryRepo:
    """Persistence for TelemetrySnapshot rows linked to runs."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def save_snapshot(self, run_id: str, snapshot: TelemetrySnapshot) -> None:
        """Store a TelemetrySnapshot for run_id."""
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO telemetry (
                  run_id, stage, latency_ms, wall_ms, torch_alloc_peak_mib,
                  nvml_used_peak_mib, nvml_vram_delta_mib, gpu_util_mean_pct,
                  sm_clock_mhz_mean, temp_c_max, power_w_mean, throttle_suspected, json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    snapshot.stage,
                    snapshot.latency_ms,
                    snapshot.wall_ms,
                    snapshot.torch_alloc_peak_mib,
                    snapshot.nvml_used_peak_mib,
                    snapshot.nvml_vram_delta_mib,
                    snapshot.gpu_util_mean_pct,
                    snapshot.sm_clock_mhz_mean,
                    snapshot.temp_c_max,
                    snapshot.power_w_mean,
                    1 if snapshot.throttle_suspected else 0,
                    snapshot.model_dump_json(),
                ),
            )

    def list_for_run(self, run_id: str) -> list[TelemetrySnapshot]:
        """Return all TelemetrySnapshots recorded for run_id."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT json FROM telemetry WHERE run_id = ?",
                (run_id,),
            ).fetchall()
        return [TelemetrySnapshot.model_validate_json(r["json"]) for r in rows]


class AuditRepo:
    """Persistence for DefectAuditRecord and normalized defect_tags."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def save_audit(
        self,
        audit: DefectAuditRecord,
        *,
        image_id: str | None = None,
    ) -> None:
        """Store a DefectAuditRecord and its confirmed/suggested defect tags."""
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO defect_audits (
                  audit_id, run_id, image_id, category, model_id, severity, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit.audit_id,
                    audit.run_id,
                    image_id or audit.image_path,
                    audit.category.value,
                    audit.model_id.value,
                    audit.severity,
                    audit.notes,
                    audit.created_at.isoformat(),
                ),
            )
            conn.execute("DELETE FROM defect_tags WHERE audit_id = ?", (audit.audit_id,))
            for code in audit.defect_codes:
                conn.execute(
                    "INSERT INTO defect_tags (audit_id, code, confirmed) VALUES (?, ?, 1)",
                    (audit.audit_id, code),
                )
            for code in audit.suggested_codes:
                if code not in audit.defect_codes:
                    conn.execute(
                        "INSERT INTO defect_tags (audit_id, code, confirmed) VALUES (?, ?, 0)",
                        (audit.audit_id, code),
                    )

    def list_tags_for_audit(self, audit_id: str) -> list[tuple[str, bool]]:
        """Return (code, confirmed) pairs for an audit."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT code, confirmed FROM defect_tags WHERE audit_id = ?",
                (audit_id,),
            ).fetchall()
        return [(str(r["code"]), bool(r["confirmed"])) for r in rows]

    def list_audits(
        self,
        *,
        category: Category | None = None,
        model_id: ModelId | None = None,
        defect_code: str | None = None,
    ) -> list[dict[str, object]]:
        """List stored audit rows with optional filters."""
        cat_val = category.value if category is not None else None
        mod_val = model_id.value if model_id is not None else None
        with self._db.connection() as conn:
            rows = conn.execute(
                """
                SELECT a.*
                FROM defect_audits a
                WHERE (? IS NULL OR a.category = ?)
                  AND (? IS NULL OR a.model_id = ?)
                  AND (
                    ? IS NULL
                    OR EXISTS (
                      SELECT 1 FROM defect_tags t
                      WHERE t.audit_id = a.audit_id AND t.code = ?
                    )
                  )
                ORDER BY a.created_at DESC
                """,
                (cat_val, cat_val, mod_val, mod_val, defect_code, defect_code),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_audits_for_run(self, run_id: str) -> list[dict[str, object]]:
        """List stored audit rows and their tags for a specific run_id."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM defect_audits WHERE run_id = ? ORDER BY created_at DESC",
                (run_id,),
            ).fetchall()
        results: list[dict[str, object]] = []
        for row in rows:
            item = dict(row)
            tags = self.list_tags_for_audit(str(item["audit_id"]))
            item["confirmed_codes"] = [code for code, confirmed in tags if confirmed]
            item["suggested_codes"] = [code for code, confirmed in tags if not confirmed]
            results.append(item)
        return results

    def save_proxies(self, run_id: str, image_id: str, proxies: dict[str, float]) -> None:
        """Upsert scalar proxy measurements for an image."""
        with self._db.connection() as conn:
            for name, value in proxies.items():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO proxies (run_id, image_id, name, value)
                    VALUES (?, ?, ?, ?)
                    """,
                    (run_id, image_id, name, float(value)),
                )


class BenchRepo:
    """Persistence for benchmark runs and cells."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def save_benchmark_run(
        self,
        benchmark_id: str,
        config_yaml: str,
        *,
        git_commit: str = "",
        env_json: str = "{}",
        created_at: datetime | None = None,
    ) -> None:
        """Create or replace a benchmark run header."""
        ts = (created_at if created_at is not None else datetime.now(UTC)).isoformat()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO benchmark_runs (
                  benchmark_id, created_at, config_yaml, git_commit, env_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (benchmark_id, ts, config_yaml, git_commit, env_json),
            )

    def save_cell(self, cell: BenchmarkCell) -> None:
        """Insert or replace a single BenchmarkCell."""
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO benchmark_cells (
                  cell_id, benchmark_id, json, category, model_id, profile,
                  status, latency_median_ms, peak_nvml_delta_mib, speedup_vs_p0
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cell.cell_id,
                    cell.benchmark_id,
                    cell.model_dump_json(),
                    cell.category.value,
                    cell.model_id.value,
                    cell.profile.value,
                    cell.status,
                    cell.latency_median_ms,
                    cell.peak_nvml_delta_mib,
                    cell.speedup_vs_p0,
                ),
            )

    def list_cells(self, benchmark_id: str) -> list[BenchmarkCell]:
        """List all BenchmarkCells for benchmark_id."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT json FROM benchmark_cells WHERE benchmark_id = ?",
                (benchmark_id,),
            ).fetchall()
        return [BenchmarkCell.model_validate_json(r["json"]) for r in rows]

    def completed_cell_ids(self, benchmark_id: str) -> set[str]:
        """Return set of cell_ids already recorded for resume support."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT cell_id FROM benchmark_cells WHERE benchmark_id = ?",
                (benchmark_id,),
            ).fetchall()
        return {str(r["cell_id"]) for r in rows}

    def list_benchmark_ids(self) -> list[str]:
        """List recorded benchmark_ids, newest first."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT benchmark_id FROM benchmark_runs ORDER BY created_at DESC",
            ).fetchall()
        return [str(r["benchmark_id"]) for r in rows]
