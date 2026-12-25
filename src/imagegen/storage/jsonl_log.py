"""Append-only JSONL mirror for runs and benchmark cells."""

from __future__ import annotations

from pathlib import Path

from imagegen.contracts import BenchmarkCell, GenerationResult


class JsonlMirror:
    """Append-only JSONL log mirror stored alongside SQLite."""

    def __init__(self, logs_dir: Path) -> None:
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.runs_path = self.logs_dir / "runs.jsonl"
        self.benchmarks_path = self.logs_dir / "benchmarks.jsonl"

    def append_run(self, result: GenerationResult) -> Path:
        """Append one GenerationResult JSON line to runs.jsonl."""
        with self.runs_path.open("a", encoding="utf-8") as fh:
            fh.write(result.model_dump_json() + "\n")
        return self.runs_path

    def append_benchmark_cell(self, cell: BenchmarkCell) -> Path:
        """Append one BenchmarkCell JSON line to benchmarks.jsonl."""
        with self.benchmarks_path.open("a", encoding="utf-8") as fh:
            fh.write(cell.model_dump_json() + "\n")
        return self.benchmarks_path

    def read_runs(self) -> list[GenerationResult]:
        """Read all GenerationResult records from runs.jsonl."""
        if not self.runs_path.is_file():
            return []
        lines = [
            line for line in self.runs_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        return [GenerationResult.model_validate_json(line) for line in lines]

    def read_benchmarks(self) -> list[BenchmarkCell]:
        """Read all BenchmarkCell records from benchmarks.jsonl."""
        if not self.benchmarks_path.is_file():
            return []
        lines = [
            line
            for line in self.benchmarks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return [BenchmarkCell.model_validate_json(line) for line in lines]
