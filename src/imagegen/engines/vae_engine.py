"""AutoencoderKL engine supporting SD1.5 VAE and madebyollin/sdxl-vae-fp16-fix."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import diffusers
import numpy as np
import torch
from PIL import Image

from imagegen.contracts import AppliedProfile, GenerationRequest, GenerationResult, ModelId

UINT8_MAX = 255.0
PIXEL_SCALE = 2.0
PIXEL_OFFSET = 1.0


class VaeEngine:
    """AutoencoderKL encode/decode roundtrip engine with NaN FP32 decode fallback."""

    def __init__(
        self,
        model_id: ModelId,
        vae: Any,
        applied_profile: AppliedProfile,
        *,
        offload_active: bool = False,
    ) -> None:
        self.model_id = model_id
        self._vae = vae
        self.applied_profile = applied_profile
        self.offload_active = offload_active
        self._last_images: list[Image.Image] = []

    def _device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        param = next(self._vae.parameters())
        return param.device, param.dtype

    @staticmethod
    def pil_to_tensor(image: Image.Image) -> torch.Tensor:
        """Convert PIL RGB image to float32 tensor in [-1, 1] with shape (1, 3, H, W)."""
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / UINT8_MAX
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor * PIXEL_SCALE - PIXEL_OFFSET

    @staticmethod
    def tensor_to_pil(tensor: torch.Tensor) -> list[Image.Image]:
        """Convert tensor in [-1, 1] with shape (B, 3, H, W) to PIL RGB images."""
        clamped = ((tensor.detach().float() + PIXEL_OFFSET) / PIXEL_SCALE).clamp(0.0, 1.0)
        arr = (clamped * UINT8_MAX).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(frame) for frame in arr]

    def decode_with_nan_guard(self, unscaled_latents: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Decode latents; on non-finite output, retry decode in FP32 and flag nan_output."""
        with torch.inference_mode():
            decoded = self._vae.decode(unscaled_latents).sample
            if torch.isfinite(decoded).all():
                return decoded, False

            orig_dtype = unscaled_latents.dtype
            self._vae.to(dtype=torch.float32)
            decoded_fp32 = self._vae.decode(unscaled_latents.to(dtype=torch.float32)).sample
            self._vae.to(dtype=orig_dtype)
            return decoded_fp32, True

    def encode_latent(
        self,
        image: Image.Image,
        *,
        use_mean: bool = True,
        seed: int = 42,
    ) -> torch.Tensor:
        """Encode a PIL image into a scaled CPU latent tensor (1, C, H/8, W/8)."""
        if self._vae is None:
            raise RuntimeError("VaeEngine has been unloaded")
        device, dtype = self._device_and_dtype()
        x = self.pil_to_tensor(image).to(device=device, dtype=dtype)
        scale = float(getattr(self._vae.config, "scaling_factor", 0.18215))
        with torch.inference_mode():
            dist = self._vae.encode(x).latent_dist
            gen = torch.Generator(device=device).manual_seed(seed)
            raw_latents = dist.mean if use_mean else dist.sample(generator=gen)
            scaled = raw_latents * scale
        return scaled.detach().cpu()

    def decode_latent(self, scaled_latents: torch.Tensor) -> tuple[Image.Image, bool]:
        """Decode a scaled latent tensor into a PIL RGB image with NaN guard."""
        if self._vae is None:
            raise RuntimeError("VaeEngine has been unloaded")
        device, dtype = self._device_and_dtype()
        scale = float(getattr(self._vae.config, "scaling_factor", 0.18215))
        unscaled = (scaled_latents / scale).to(device=device, dtype=dtype)
        decoded, nan_triggered = self.decode_with_nan_guard(unscaled)
        return self.tensor_to_pil(decoded)[0], nan_triggered

    def roundtrip(
        self,
        image: Image.Image,
        *,
        use_mean: bool = True,
        noise_sigma: float = 0.0,
        seed: int = 42,
    ) -> tuple[Image.Image, torch.Tensor, bool]:
        """Encode image to latents, optionally perturb with N(0,1)*sigma*std, and decode."""
        if self._vae is None:
            raise RuntimeError("VaeEngine has been unloaded")

        scaled_latents = self.encode_latent(image, use_mean=use_mean, seed=seed)
        if noise_sigma > 0.0:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            std = float(scaled_latents.std()) or 1.0
            noise = torch.randn(scaled_latents.shape, generator=gen, dtype=scaled_latents.dtype)
            scaled_latents = scaled_latents + noise_sigma * std * noise

        out_img, nan_triggered = self.decode_latent(scaled_latents)
        return out_img, scaled_latents, nan_triggered

    def _source_image_for_request(self, request: GenerationRequest) -> Image.Image:
        if request.init_latents_ref:
            ref_path = Path(request.init_latents_ref)
            if ref_path.is_file():
                with Image.open(ref_path) as img:
                    return img.convert("RGB").resize((request.width, request.height))

        rng = np.random.default_rng(request.seed)
        h, w = request.height, request.width
        yy, xx = np.mgrid[0:h, 0:w]
        r = ((xx / max(1, w - 1)) * UINT8_MAX).astype(np.uint8)
        g = ((yy / max(1, h - 1)) * UINT8_MAX).astype(np.uint8)
        b = rng.integers(32, 224, size=(h, w), dtype=np.uint8)
        return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")

    def pop_images(self) -> list[Image.Image]:
        """Return and clear generated PIL images from the last generate() call."""
        imgs = list(self._last_images)
        self._last_images = []
        return imgs

    def generate(
        self,
        request: GenerationRequest,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        """Run a VAE encode/decode roundtrip for GenerationRequest."""
        src = self._source_image_for_request(request)
        out_img, _latents, nan_triggered = self.roundtrip(src, seed=request.seed)
        self._last_images = [out_img]

        degradations = ["nan_output"] if nan_triggered else []
        status = "degraded" if nan_triggered else "ok"
        return GenerationResult(
            run_id=request.request_id,
            request=request,
            status=status,
            degradations=degradations,
            applied_profile=self.applied_profile,
            effective_width=out_img.width,
            effective_height=out_img.height,
            effective_steps=1,
            image_paths=[],
            telemetry=None,
            proxies={},
            created_at=datetime.now(UTC),
            prompt_hash=request.prompt_hash(),
            library_versions={"torch": torch.__version__, "diffusers": diffusers.__version__},
        )

    def unload(self) -> None:
        """Drop model and cached image references."""
        self._last_images = []
        self._vae = None

    def torch_modules(self) -> Iterable[Any]:
        """Yield the underlying AutoencoderKL module for manager eviction."""
        return [self._vae] if self._vae is not None else []
