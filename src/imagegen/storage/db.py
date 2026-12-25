"""SQLite connection management and idempotent PRAGMA user_version migrations."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 1

_MIGRATION_V1 = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  category TEXT,
  model_id TEXT,
  profile TEXT,
  status TEXT,
  seed INTEGER,
  steps INTEGER,
  cfg REAL,
  scheduler TEXT,
  truncation REAL,
  width INTEGER,
  height INTEGER,
  prompt TEXT,
  imagenet_class TEXT,
  prompt_hash TEXT,
  request_json TEXT NOT NULL,
  result_json TEXT NOT NULL,
  degradations TEXT,
  error TEXT
);

CREATE TABLE IF NOT EXISTS images (
  image_id TEXT PRIMARY KEY,
  run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
  idx INTEGER,
  path TEXT NOT NULL,
  sha256 TEXT,
  width INTEGER,
  height INTEGER
);

CREATE TABLE IF NOT EXISTS telemetry (
  run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
  stage TEXT,
  latency_ms REAL,
  wall_ms REAL,
  torch_alloc_peak_mib REAL,
  nvml_used_peak_mib REAL,
  nvml_vram_delta_mib REAL,
  gpu_util_mean_pct REAL,
  sm_clock_mhz_mean REAL,
  temp_c_max REAL,
  power_w_mean REAL,
  throttle_suspected INTEGER,
  json TEXT
);

CREATE TABLE IF NOT EXISTS proxies (
  run_id TEXT,
  image_id TEXT,
  name TEXT,
  value REAL,
  PRIMARY KEY (image_id, name)
);

CREATE TABLE IF NOT EXISTS defect_audits (
  audit_id TEXT PRIMARY KEY,
  run_id TEXT,
  image_id TEXT,
  category TEXT,
  model_id TEXT,
  severity INTEGER,
  notes TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS defect_tags (
  audit_id TEXT REFERENCES defect_audits(audit_id) ON DELETE CASCADE,
  code TEXT,
  confirmed INTEGER
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
  benchmark_id TEXT PRIMARY KEY,
  created_at TEXT,
  config_yaml TEXT,
  git_commit TEXT,
  env_json TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_cells (
  cell_id TEXT PRIMARY KEY,
  benchmark_id TEXT REFERENCES benchmark_runs(benchmark_id),
  json TEXT,
  category TEXT,
  model_id TEXT,
  profile TEXT,
  status TEXT,
  latency_median_ms REAL,
  peak_nvml_delta_mib REAL,
  speedup_vs_p0 REAL
);

CREATE INDEX IF NOT EXISTS idx_runs_filters
  ON runs(category, model_id, profile, created_at);

CREATE INDEX IF NOT EXISTS idx_tags_code
  ON defect_tags(code);
"""


class Database:
    """SQLite wrapper with idempotent schema migrations via PRAGMA user_version."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Open a configured SQLite connection and commit/rollback cleanly."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def schema_version(self) -> int:
        """Read current PRAGMA user_version."""
        with self.connection() as conn:
            row = conn.execute("PRAGMA user_version;").fetchone()
            return int(row[0]) if row is not None else 0

    def migrate(self) -> int:
        """Apply pending migrations idempotently and return final schema version."""
        with self.connection() as conn:
            row = conn.execute("PRAGMA user_version;").fetchone()
            current = int(row[0]) if row is not None else 0
            if current < SCHEMA_VERSION:
                conn.executescript(_MIGRATION_V1)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
                current = SCHEMA_VERSION
        return current
