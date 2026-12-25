"""Gradio UI state schema (stores IDs only, never tensors or pipelines)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class UiStateIds:
    """IDs persisted in gr.State across tabs."""

    last_run_id: str | None = None
    last_benchmark_id: str | None = None
    compare_pair: tuple[str, str] | None = None
