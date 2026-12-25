"""Stable Diffusion 1.5 engine (safety checker disabled for unfiltered research audit)."""

from __future__ import annotations

from typing import Any

from imagegen.contracts import AppliedProfile, ModelId
from imagegen.engines.diffusion_engine import DiffusionEngine


class SD15Engine(DiffusionEngine):
    """SD 1.5 engine supporting scheduler switching and P0..P3 profiles."""

    allow_scheduler_switch: bool = True

    def __init__(
        self,
        pipe: Any,
        applied_profile: AppliedProfile,
        *,
        offload_active: bool = False,
    ) -> None:
        super().__init__(
            ModelId.SD15,
            pipe,
            applied_profile,
            offload_active=offload_active,
        )
