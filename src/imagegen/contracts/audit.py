"""Defect audit record contract for Tab 5 manual and proxy-assisted tagging."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from imagegen.contracts.enums import Category, ModelId
from imagegen.contracts.request import Base


class DefectAuditRecord(Base):
    """Structured defect inspection record tied to a generated image."""

    audit_id: str
    run_id: str
    image_path: str
    category: Category
    model_id: ModelId
    defect_codes: list[str]
    severity: Literal[0, 1, 2, 3]
    suggested_codes: list[str] = Field(default_factory=list)
    proxies: dict[str, float]
    proxy_flags: dict[str, Literal["pass", "warn", "fail"]]
    notes: str = ""
    auditor: str = "manual"
    created_at: datetime
