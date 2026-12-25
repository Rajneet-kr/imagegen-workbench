"""Shared DiffusionEngine base handling seeds, cancellation, schedulers, and NaN guard."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any

import diffusers
import numpy as np
import torch
from PIL import Image

from imagegen.contracts import AppliedProfile, GenerationRequest, GenerationResult, ModelId
from imagegen.engines.schedulers import apply_scheduler
from imagegen.manager.model_manager import CancelledByManager

UINT8_MAX = 255.0


class DiffusionEngine:
    """Base engine for Diffusers text-to-image pipelines."""

    allow_scheduler_switch: bool = True

    def __init__(
        self,
        model_id: ModelId,
        pipe: Any,
        applied_profile: AppliedProfile,
        *,
        offload_active: bool = False,
    ) -> None:
        self.model_id = model_id
        self._pipe = pipe
        self.applied_profile = applied_profile
        self.offload_active = offload_active
        self._last_images: list[Image.Image] = []

    def _effective_params(self, request: GenerationRequest) -> tuple[int, float]:
        return request.steps, request.cfg

    def _build_call_kwargs(
        self,
        request: GenerationRequest,
        steps: int,
        cfg: float,
        generator: torch.Generator,
        cancel_check: Callable[[], bool] | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "prompt": request.prompt or "",
            "num_inference_steps": steps,
            "guidance_scale": cfg,
            "width": request.width,
            "height": request.height,
            "num_images_per_prompt": request.num_images,
            "generator": generator,
            "output_type": "pt",
        }
        if request.negative_prompt:
            kwargs["negative_prompt"] = request.negative_prompt
        if cancel_check is not None:

            def _on_step_end(
                _pipe: Any, _step: int, _timestep: int, callback_kwargs: dict[str, Any]
            ) -> dict[str, Any]:
                if cancel_check():
                    raise CancelledByManager("Generation cancelled between denoising steps")
                return callback_kwargs

            kwargs["callback_on_step_end"] = _on_step_end
        return kwargs

    @staticmethod
    def _pt_to_pil(tensor: torch.Tensor) -> list[Image.Image]:
        arr = (
            tensor.detach()
            .float()
            .clamp(0.0, 1.0)
            .mul(UINT8_MAX)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        return [Image.fromarray(frame, mode="RGB") for frame in arr]

    def _generator_device(self) -> str:
        exec_dev = getattr(self._pipe, "_execution_device", None)
        if exec_dev is not None and str(exec_dev) != "cpu":
            return str(exec_dev)
        return "cuda" if torch.cuda.is_available() else "cpu"

    def pop_images(self) -> list[Image.Image]:
        """Return and clear generated PIL images from the last generate() call."""
        imgs = list(self._last_images)
        self._last_images = []
        return imgs

    def generate_with_latents(
        self,
        request: GenerationRequest,
        init_latents: torch.Tensor,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[list[Image.Image], GenerationResult]:
        """Run diffusion inference from caller-supplied initial noise latents."""
        res = self._run_diffusion(request, init_latents=init_latents, cancel_check=cancel_check)
        return self.pop_images(), res

    def generate(
        self,
        request: GenerationRequest,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        """Run diffusion inference with deterministic generator, cancellation, and NaN guard."""
        return self._run_diffusion(request, init_latents=None, cancel_check=cancel_check)

    def _run_diffusion(
        self,
        request: GenerationRequest,
        *,
        init_latents: torch.Tensor | None,
        cancel_check: Callable[[], bool] | None,
    ) -> GenerationResult:
        if self._pipe is None:
            raise RuntimeError("DiffusionEngine has been unloaded")

        if self.allow_scheduler_switch and hasattr(self._pipe, "scheduler"):
            apply_scheduler(self._pipe, request.scheduler)

        steps, cfg = self._effective_params(request)
        gen = torch.Generator(device=self._generator_device()).manual_seed(request.seed)
        kwargs = self._build_call_kwargs(request, steps, cfg, gen, cancel_check)
        if init_latents is not None:
            unet = getattr(self._pipe, "unet", None)
            target_dtype = init_latents.dtype
            if unet is not None and hasattr(unet, "parameters"):
                with contextlib.suppress(StopIteration):
                    target_dtype = next(unet.parameters()).dtype
            kwargs["latents"] = init_latents.to(device=self._generator_device(), dtype=target_dtype)

        with torch.inference_mode():
            out = self._pipe(**kwargs).images

        nan_detected = not bool(torch.isfinite(out).all())
        degradations: list[str] = []

        if nan_detected:
            degradations.append("nan_output")
            vae = getattr(self._pipe, "vae", None)
            if vae is not None:
                kwargs["output_type"] = "latent"
                gen_retry = torch.Generator(device=self._generator_device()).manual_seed(
                    request.seed
                )
                kwargs["generator"] = gen_retry
                with torch.inference_mode():
                    latents = self._pipe(**kwargs).images
                    orig_dtype = vae.dtype
                    vae.to(dtype=torch.float32)
                    scale = float(getattr(vae.config, "scaling_factor", 0.18215))
                    decoded = vae.decode(latents.to(dtype=torch.float32) / scale).sample
                    vae.to(dtype=orig_dtype)
                    out = ((decoded + 1.0) / 2.0).clamp(0.0, 1.0)
            else:
                out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)

        images = self._pt_to_pil(out)
        # Guard against rare all-zero output even when finite
        if (
            images
            and all(np.asarray(img).max() == 0 for img in images)
            and "nan_output" not in degradations
        ):
            degradations.append("nan_output")

        self._last_images = images
        status = "degraded" if degradations else "ok"
        return GenerationResult(
            run_id=request.request_id,
            request=request,
            status=status,
            degradations=degradations,
            applied_profile=self.applied_profile,
            effective_width=request.width,
            effective_height=request.height,
            effective_steps=steps,
            image_paths=[],
            telemetry=None,
            proxies={},
            created_at=datetime.now(UTC),
            prompt_hash=request.prompt_hash(),
            library_versions={"torch": torch.__version__, "diffusers": diffusers.__version__},
        )

    def unload(self) -> None:
        """Release pipeline and cached image references."""
        self._last_images = []
        self._pipe = None

    def torch_modules(self) -> Iterable[Any]:
        """Yield the underlying pipeline for manager eviction."""
        return [self._pipe] if self._pipe is not None else []
