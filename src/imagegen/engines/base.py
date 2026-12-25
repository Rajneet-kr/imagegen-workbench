"""Base Protocol for generative and autoencoder engines."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Protocol, runtime_checkable

from imagegen.contracts import AppliedProfile, GenerationRequest, GenerationResult, ModelId


@runtime_checkable
class ImageEngine(Protocol):
    """Pure engine contract consumed by services and managed by ModelManager."""

    model_id: ModelId
    applied_profile: AppliedProfile
    offload_active: bool

    def generate(
        self,
        request: GenerationRequest,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        """Execute inference for a single GenerationRequest."""
        ...

    def unload(self) -> None:
        """Release internal tensors, generators, cached embeddings, and pipeline hooks."""
        ...

    def torch_modules(self) -> Iterable[Any]:
        """Return underlying torch modules/pipelines for CPU move or hook cleanup."""
        ...
