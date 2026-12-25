"""Test doubles for ModelManager, OOM ladder, NVML, CUDA, pipelines, and engines."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import torch
from diffusers.schedulers import DDIMScheduler
from PIL import Image

from imagegen.contracts import (
    AppliedProfile,
    GenerationRequest,
    GenerationResult,
    ModelId,
    ProfileId,
)
from imagegen.telemetry.nvml_sampler import NvmlSample


class FakeCuda:
    """Fake CUDA memory and cleanup backend tracking exact call order."""

    def __init__(self, *, available: bool = True, leak_bytes: int = 0) -> None:
        self._available = available
        self.leak_bytes = leak_bytes
        self.allocated_bytes = 0
        self.reserved_bytes = 0
        self.peak_allocated_bytes = 0
        self.peak_reserved_bytes = 0
        self.calls: list[str] = []

    def allocate(self, n_bytes: int) -> None:
        self.allocated_bytes += n_bytes
        self.reserved_bytes = max(self.reserved_bytes, self.allocated_bytes)
        self.peak_allocated_bytes = max(self.peak_allocated_bytes, self.allocated_bytes)
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, self.reserved_bytes)

    def free_all(self) -> None:
        self.allocated_bytes = self.leak_bytes

    def is_available(self) -> bool:
        return self._available

    def reset_peak_memory_stats(self) -> None:
        self.calls.append("reset_peak")
        self.peak_allocated_bytes = self.allocated_bytes
        self.peak_reserved_bytes = self.reserved_bytes

    def synchronize(self) -> None:
        self.calls.append("synchronize")

    def empty_cache(self) -> None:
        self.calls.append("empty_cache")
        self.reserved_bytes = self.allocated_bytes

    def ipc_collect(self) -> None:
        self.calls.append("ipc_collect")

    def memory_allocated(self) -> int:
        return self.allocated_bytes

    def memory_reserved(self) -> int:
        return self.reserved_bytes

    def max_memory_allocated(self) -> int:
        return self.peak_allocated_bytes

    def max_memory_reserved(self) -> int:
        return self.peak_reserved_bytes


class FakeNvml:
    """Injectable NVML backend returning scripted or constant device samples."""

    def __init__(
        self,
        *,
        free_mib: float = 7500.0,
        used_mib: float = 688.0,
        total_mib: float = 8188.0,
        samples: list[NvmlSample] | None = None,
    ) -> None:
        self._samples = list(samples) if samples is not None else []
        self._default = NvmlSample(
            used_mib=used_mib,
            free_mib=free_mib,
            total_mib=total_mib,
            gpu_util_pct=25.0,
            sm_clock_mhz=2100.0,
            temp_c=52.0,
            power_w=35.0,
        )
        self._idx = 0

    def driver_version(self) -> str:
        return "610.91"

    def gpu_name(self, device_index: int = 0) -> str:
        return "NVIDIA GeForce RTX 4060 Laptop GPU (Fake)"

    def sample(self, device_index: int = 0) -> NvmlSample:
        if not self._samples:
            return self._default
        s = self._samples[min(self._idx, len(self._samples) - 1)]
        self._idx += 1
        return s


class FakeModule:
    """Fake torch module / pipeline recording .to('cpu') and hook cleanup calls."""

    def __init__(self, cuda: FakeCuda | None = None, alloc_bytes: int = 0) -> None:
        self._cuda = cuda
        self._alloc_bytes = alloc_bytes
        self.calls: list[str] = []
        self.device = "cuda"

    def to(self, device: str) -> FakeModule:
        self.calls.append(f"to:{device}")
        self.device = device
        if device == "cpu" and self._cuda is not None:
            self._cuda.free_all()
        return self

    def maybe_free_model_hooks(self) -> None:
        self.calls.append("maybe_free_model_hooks")
        if self._cuda is not None:
            self._cuda.free_all()


class FakeUnet:
    """Fake UNet recording set_attn_processor calls."""

    def __init__(self) -> None:
        self.attn_processor: Any = None

    def set_attn_processor(self, proc: Any) -> None:
        self.attn_processor = proc


class FakeDiffusionPipeline:
    """Fake Diffusers pipeline for profile, scheduler, and engine unit tests."""

    def __init__(self, *, return_nan: bool = False) -> None:
        self.unet = FakeUnet()
        self.scheduler = DDIMScheduler()
        self.vae_slicing_enabled = False
        self.vae_tiling_enabled = False
        self.offload_mode = "none"
        self._execution_device = "cpu"
        self._return_nan = return_nan
        self.last_call_kwargs: dict[str, Any] = {}
        self.vae = FakeVAE(return_nan=return_nan)

    def enable_vae_slicing(self) -> None:
        self.vae_slicing_enabled = True

    def disable_vae_slicing(self) -> None:
        self.vae_slicing_enabled = False

    def enable_vae_tiling(self) -> None:
        self.vae_tiling_enabled = True

    def disable_vae_tiling(self) -> None:
        self.vae_tiling_enabled = False

    def enable_model_cpu_offload(self) -> None:
        self.offload_mode = "model"

    def enable_sequential_cpu_offload(self) -> None:
        self.offload_mode = "sequential"

    def to(self, *_args: Any, **_kwargs: Any) -> FakeDiffusionPipeline:
        return self

    def __call__(self, **kwargs: Any) -> SimpleNamespace:
        self.last_call_kwargs = dict(kwargs)
        b = int(kwargs.get("num_images_per_prompt", 1))
        h = int(kwargs.get("height", 64))
        w = int(kwargs.get("width", 64))
        if kwargs.get("output_type") == "latent":
            return SimpleNamespace(images=torch.zeros((b, 4, h // 8, w // 8), dtype=torch.float32))
        if self._return_nan:
            return SimpleNamespace(
                images=torch.full((b, 3, h, w), float("nan"), dtype=torch.float32)
            )
        tensor = torch.linspace(0.1, 0.9, steps=b * 3 * h * w, dtype=torch.float32).reshape(
            b, 3, h, w
        )
        return SimpleNamespace(images=tensor)


class FakeVAE(torch.nn.Module):
    """Fake AutoencoderKL returning deterministic latents/decoded images (or NaN once)."""

    def __init__(self, *, return_nan: bool = False) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.config = SimpleNamespace(scaling_factor=0.18215)
        self._return_nan = return_nan

    @property
    def dtype(self) -> torch.dtype:
        return self.weight.dtype

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        b, _, h, w = x.shape
        mean = torch.zeros((b, 4, h // 8, w // 8), dtype=self.dtype, device=x.device)
        dist = SimpleNamespace(mean=mean, sample=lambda generator=None: mean + 0.1)
        return SimpleNamespace(latent_dist=dist)

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        b, _, lh, lw = z.shape
        if self._return_nan and self.dtype != torch.float32:
            return SimpleNamespace(
                sample=torch.full((b, 3, lh * 8, lw * 8), float("nan"), dtype=self.dtype)
            )
        sample = torch.zeros((b, 3, lh * 8, lw * 8), dtype=torch.float32, device=z.device)
        sample[:, 0] = 0.5
        return SimpleNamespace(sample=sample)


class FakeBigGAN(torch.nn.Module):
    """Fake BigGAN generator returning deterministic [-1, 1] outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))

    def forward(
        self, z: torch.Tensor, class_vector: torch.Tensor, truncation: float
    ) -> torch.Tensor:
        b = z.shape[0]
        return torch.linspace(-0.8, 0.8, steps=b * 3 * 256 * 256, dtype=torch.float32).reshape(
            b, 3, 256, 256
        )


class FakeEngine:
    """Stub ImageEngine for ModelManager and SynthesisService unit tests."""

    def __init__(  # noqa: PLR0913
        self,
        model_id: ModelId,
        profile: ProfileId,
        *,
        cuda: FakeCuda | None = None,
        alloc_bytes: int = 100 * 1024 * 1024,
        offload_active: bool = False,
        produce_images: bool = False,
    ) -> None:
        self.model_id = model_id
        self.offload_active = offload_active
        self.applied_profile = AppliedProfile(
            profile=profile,
            dtype="fp16" if profile in {ProfileId.P1, ProfileId.P2, ProfileId.P3} else "fp32",
            tf32_matmul=profile != ProfileId.P0,
            tf32_cudnn=profile != ProfileId.P0,
            attention="sdpa" if profile in {ProfileId.P2, ProfileId.P3} else "vanilla",
            vae_slicing=profile in {ProfileId.P2, ProfileId.P3},
            vae_tiling=False,
            cpu_offload="model" if offload_active else "none",
        )
        self._cuda = cuda
        if self._cuda is not None:
            self._cuda.allocate(alloc_bytes)
        self.module = FakeModule(cuda=cuda, alloc_bytes=alloc_bytes)
        self.unloaded = False
        self._produce_images = produce_images
        self._last_images: list[Image.Image] = []
        self._image_cls = Image

    def pop_images(self) -> list[Any]:
        imgs = list(self._last_images)
        self._last_images = []
        return imgs

    def generate(
        self,
        request: GenerationRequest,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        if self._produce_images:
            self._last_images = [
                self._image_cls.new("RGB", (request.width, request.height), color=(40, 120, 200))
                for _ in range(request.num_images)
            ]
        return GenerationResult(
            run_id=request.request_id,
            request=request,
            status="ok",
            degradations=[],
            applied_profile=self.applied_profile,
            effective_width=request.width,
            effective_height=request.height,
            effective_steps=request.steps,
            image_paths=[],
            telemetry=None,
            proxies={},
            error=None,
            created_at=datetime.now(UTC),
            prompt_hash=request.prompt_hash(),
            library_versions={"torch": "fake"},
        )

    def unload(self) -> None:
        self._last_images = []
        self.unloaded = True

    def torch_modules(self) -> Iterable[Any]:
        return [self.module]
