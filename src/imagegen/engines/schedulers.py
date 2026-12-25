"""Diffusers scheduler factory for DDIM, Euler a, and DPM++ 2M."""

from __future__ import annotations

from typing import Any

from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
)

from imagegen.contracts import SchedulerId

_SCHEDULER_CLASSES: dict[SchedulerId, type[Any]] = {
    SchedulerId.DDIM: DDIMScheduler,
    SchedulerId.EULER_A: EulerAncestralDiscreteScheduler,
    SchedulerId.DPMPP_2M: DPMSolverMultistepScheduler,
}


def create_scheduler(scheduler_id: SchedulerId, config: dict[str, Any]) -> Any:
    """Instantiate a Diffusers scheduler from an existing scheduler config."""
    cls = _SCHEDULER_CLASSES[scheduler_id]
    return cls.from_config(config)


def apply_scheduler(pipe: Any, scheduler_id: SchedulerId) -> Any:
    """Swap pipe.scheduler to the requested SchedulerId."""
    scheduler = create_scheduler(scheduler_id, pipe.scheduler.config)
    pipe.scheduler = scheduler
    return scheduler
