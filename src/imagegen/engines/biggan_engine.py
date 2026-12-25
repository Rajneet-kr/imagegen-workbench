"""BigGAN-deep-256 engine with static ImageNet-1k class indexing (no nltk)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch
from PIL import Image
from pytorch_pretrained_biggan import one_hot_from_int, truncated_noise_sample

from imagegen.contracts import AppliedProfile, GenerationRequest, GenerationResult, ModelId
from imagegen.settings import ModelsRegistry

BIGGAN_DIM_Z = 128
BIGGAN_RES = 256
UINT8_MAX = 255.0


class BigGanEngine:
    """Class-conditional BigGAN-deep-256 generator engine."""

    def __init__(
        self,
        model: Any,
        applied_profile: AppliedProfile,
        *,
        models_registry: ModelsRegistry | None = None,
        offload_active: bool = False,
    ) -> None:
        self.model_id = ModelId.BIGGAN_DEEP_256
        self._model = model
        self.applied_profile = applied_profile
        self._registry = models_registry
        self.offload_active = offload_active
        self._last_images: list[Image.Image] = []

    def resolve_class_index(self, imagenet_class: str | int | None) -> int:
        """Resolve an ImageNet class name or integer index without requiring nltk."""
        if imagenet_class is None:
            return 292  # tiger
        if isinstance(imagenet_class, int):
            return imagenet_class
        stripped = imagenet_class.strip()
        if stripped.isdigit():
            return int(stripped)
        if self._registry is not None:
            return self._registry.resolve_biggan_class_index(stripped)
        raise KeyError(f"Cannot resolve BigGAN ImageNet class without registry: {imagenet_class!r}")

    def _device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        param = next(self._model.parameters())
        return param.device, param.dtype

    @staticmethod
    def tensor_to_pil(tensor: torch.Tensor) -> list[Image.Image]:
        """Rescale BigGAN [-1, 1] output tensor (B, 3, H, W) to [0, 255] PIL images."""
        arr = tensor.detach().float().cpu().numpy().transpose((0, 2, 3, 1))
        scaled = np.clip(((arr + 1.0) / 2.0) * UINT8_MAX, 0.0, UINT8_MAX).astype(np.uint8)
        return [Image.fromarray(frame, mode="RGB") for frame in scaled]

    def pop_images(self) -> list[Image.Image]:
        """Return and clear generated PIL images from the last generate() call."""
        imgs = list(self._last_images)
        self._last_images = []
        return imgs

    def generate_from_vectors(
        self,
        z_vec: torch.Tensor,
        class_vector: torch.Tensor,
        truncation: float,
    ) -> tuple[list[Image.Image], bool]:
        """Run BigGAN forward pass directly from prebuilt z and class vectors."""
        if self._model is None:
            raise RuntimeError("BigGanEngine has been unloaded")
        device, dtype = self._device_and_dtype()
        z = z_vec.to(device=device, dtype=dtype)
        c = class_vector.to(device=device, dtype=dtype)
        with torch.inference_mode():
            out = self._model(z, c, float(truncation))
        nan_detected = not bool(torch.isfinite(out).all())
        if nan_detected:
            out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        return self.tensor_to_pil(out), nan_detected

    def generate(
        self,
        request: GenerationRequest,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        """Generate class-conditional samples using truncated normal z and one-hot class."""
        if self._model is None:
            raise RuntimeError("BigGanEngine has been unloaded")

        class_idx = self.resolve_class_index(request.imagenet_class)
        z_np = truncated_noise_sample(
            batch_size=request.num_images,
            dim_z=BIGGAN_DIM_Z,
            truncation=request.truncation,
            seed=request.seed,
        )
        c_np = one_hot_from_int(class_idx, batch_size=request.num_images)
        images, nan_detected = self.generate_from_vectors(
            torch.from_numpy(z_np), torch.from_numpy(c_np), request.truncation
        )
        self._last_images = images
        degradations = ["nan_output"] if nan_detected else []
        status = "degraded" if nan_detected else "ok"

        return GenerationResult(
            run_id=request.request_id,
            request=request,
            status=status,
            degradations=degradations,
            applied_profile=self.applied_profile,
            effective_width=BIGGAN_RES,
            effective_height=BIGGAN_RES,
            effective_steps=1,
            image_paths=[],
            telemetry=None,
            proxies={},
            created_at=datetime.now(UTC),
            prompt_hash=request.prompt_hash(),
            library_versions={"torch": torch.__version__, "pytorch_pretrained_biggan": "0.1.1"},
        )

    def unload(self) -> None:
        """Release BigGAN model and cached image references."""
        self._last_images = []
        self._model = None

    def torch_modules(self) -> Iterable[Any]:
        """Yield the underlying BigGAN module for manager eviction."""
        return [self._model] if self._model is not None else []
