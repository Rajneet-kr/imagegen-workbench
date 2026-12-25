"""Generation result contract returned by engines and services."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from imagegen.contracts.request import Base, GenerationRequest
from imagegen.contracts.telemetry import AppliedProfile, TelemetrySnapshot


class GenerationResult(Base):
    """Structured outcome of a single synthesis execution (including OOM/errors)."""

    run_id: str
    request: GenerationRequest
    status: Literal["ok", "degraded", "oom_failed", "error", "unsupported"]
    degradations: list[str] = Field(default_factory=list)
    applied_profile: AppliedProfile | None
    effective_width: int
    effective_height: int
    effective_steps: int
    image_paths: list[str]
    telemetry: TelemetrySnapshot | None
    proxies: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    created_at: datetime
    prompt_hash: str
    library_versions: dict[str, str]
