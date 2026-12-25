"""SDXL-Turbo engine forcing CFG=0.0, steps 1..4, and fp16-fix VAE."""

from __future__ import annotations

from typing import Any

from imagegen.contracts import AppliedProfile, GenerationRequest, ModelId
from imagegen.engines.diffusion_engine import DiffusionEngine

TURBO_MIN_STEPS = 1
TURBO_MAX_STEPS = 4


class SdxlTurboEngine(DiffusionEngine):
    """SDXL-Turbo distilled engine (guidance_scale=0.0, 1..4 steps, model CPU offload)."""

    allow_scheduler_switch: bool = False

    def __init__(
        self,
        pipe: Any,
        applied_profile: AppliedProfile,
        *,
        offload_active: bool = True,
    ) -> None:
        super().__init__(
            ModelId.SDXL_TURBO,
            pipe,
            applied_profile,
            offload_active=offload_active,
        )

    def _effective_params(self, request: GenerationRequest) -> tuple[int, float]:
        clamped_steps = max(TURBO_MIN_STEPS, min(TURBO_MAX_STEPS, request.steps))
        return clamped_steps, 0.0
