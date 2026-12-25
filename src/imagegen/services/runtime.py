"""WorkbenchServices container wiring runtime controls, config metadata, and services."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from imagegen.contracts import Category, ManagerStatus
from imagegen.manager import ModelManager
from imagegen.services.arena import ArenaService
from imagegen.services.audit import AuditService
from imagegen.services.history import HistoryService
from imagegen.services.latent import LatentService
from imagegen.services.optimization import OptimizationService
from imagegen.services.report import ReportService
from imagegen.services.synthesis import SynthesisService
from imagegen.settings import AppSettings, ModelsRegistry


@dataclass
class WorkbenchServices:
    """Thin service facade consumed by the Gradio UI (UI imports services only)."""

    settings: AppSettings
    models_registry: ModelsRegistry
    categories: dict[Category, dict[str, Any]]
    manager: ModelManager
    synthesis: SynthesisService
    arena: ArenaService | None = None
    latent: LatentService | None = None
    optimization: OptimizationService | None = None
    audit: AuditService | None = None
    history: HistoryService | None = None
    report: ReportService | None = None

    def vram_status(self) -> ManagerStatus:
        """Return live ModelManager and NVML VRAM telemetry."""
        return self.manager.status()

    def unload_gpu(self) -> ManagerStatus:
        """Evict any resident model and return updated status."""
        self.manager.evict()
        return self.manager.status()

    def set_offline(self, enabled: bool) -> bool:
        """Toggle offline mode for subsequent model loads."""
        self.settings.offline = enabled
        os.environ["HF_HUB_OFFLINE"] = "1" if enabled else "0"
        return enabled

    def is_offline(self) -> bool:
        """Return current offline mode flag."""
        return self.settings.offline

    def imagenet_class_choices(self) -> list[str]:
        """Return ordered ImageNet class labels configured for BigGAN."""
        classes: list[str] = []
        for cat in Category:
            cat_spec = self.categories.get(cat, {})
            for name in cat_spec.get("biggan", {}).get("classes", []):
                if name not in classes:
                    classes.append(name)
        return classes
