"""GPU VRAM lifecycle management, eviction protocol, and OOM recovery ladder."""

from imagegen.manager.loaders import build_default_loaders, build_vram_estimates
from imagegen.manager.model_manager import (
    CancelledByManager,
    InsufficientVramError,
    LoaderFactory,
    ManagerBackends,
    ModelManager,
)
from imagegen.manager.oom import (
    OomContext,
    OomLadderCallbacks,
    OomLadderConfig,
    build_pipeline_oom_callbacks,
    run_with_oom_ladder,
)
from imagegen.manager.vram import (
    BudgetCheckResult,
    CudaCleanupBackend,
    TorchCudaCleanupBackend,
    budget_check,
    cleanup_cuda,
)

__all__ = [
    "BudgetCheckResult",
    "CancelledByManager",
    "CudaCleanupBackend",
    "InsufficientVramError",
    "LoaderFactory",
    "ManagerBackends",
    "ModelManager",
    "OomContext",
    "OomLadderCallbacks",
    "OomLadderConfig",
    "TorchCudaCleanupBackend",
    "budget_check",
    "build_default_loaders",
    "build_pipeline_oom_callbacks",
    "build_vram_estimates",
    "cleanup_cuda",
    "run_with_oom_ladder",
]
