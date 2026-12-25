"""Auxiliary CLIP ViT-B/32 wrapper with NVML headroom-aware GPU/CPU device policy."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from imagegen.telemetry.nvml_sampler import NvmlBackend, NvmlSampler

DEFAULT_CLIP_REPO = "openai/clip-vit-base-patch32"
DEFAULT_MIN_HEADROOM_MIB = 1024.0
DEFAULT_HF_HOME = r"E:\hf_cache"
MIN_IMAGES_FOR_PAIRWISE = 2


def resolve_clip_device(
    *,
    min_headroom_mib: float = DEFAULT_MIN_HEADROOM_MIB,
    nvml_backend: NvmlBackend | None = None,
    cuda_available: bool | None = None,
) -> torch.device:
    """Implement device_policy: gpu_if_headroom_else_cpu."""
    has_cuda = torch.cuda.is_available() if cuda_available is None else cuda_available
    if not has_cuda:
        return torch.device("cpu")
    sample = NvmlSampler(backend=nvml_backend).current_sample()
    if sample is None or sample.free_mib < min_headroom_mib:
        return torch.device("cpu")
    return torch.device("cuda")


def _unwrap_features(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported CLIP feature output type: {type(output)!r}")


def _l2_normalize(vec: torch.Tensor) -> torch.Tensor:
    norms = vec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return vec / norms


class ClipScorer:
    """Lazy-loading CLIP scorer for alignment, GAN diversity, and interpolation smoothness."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        repo_id: str = DEFAULT_CLIP_REPO,
        hf_home: Path | None = None,
        offline: bool = False,
        min_headroom_mib: float = DEFAULT_MIN_HEADROOM_MIB,
        nvml_backend: NvmlBackend | None = None,
        model: Any = None,
        processor: Any = None,
    ) -> None:
        self._repo_id = repo_id
        self._hf_home = Path(hf_home or os.environ.get("HF_HOME", DEFAULT_HF_HOME))
        self._offline = offline
        self._min_headroom_mib = min_headroom_mib
        self._nvml_backend = nvml_backend
        self._model = model
        self._processor = processor
        self._device: torch.device | None = None

    @property
    def device(self) -> torch.device:
        """Return the resolved execution device (CPU or CUDA)."""
        if self._device is None:
            self._device = resolve_clip_device(
                min_headroom_mib=self._min_headroom_mib,
                nvml_backend=self._nvml_backend,
            )
        return self._device

    def _ensure_loaded(self) -> None:
        dev = self.device
        if self._model is not None and self._processor is not None:
            return
        hub_cache = self._hf_home / "hub"
        hub_cache.mkdir(parents=True, exist_ok=True)
        local_only = self._offline or os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        self._processor = CLIPProcessor.from_pretrained(
            self._repo_id,
            cache_dir=hub_cache,
            local_files_only=local_only,
        )
        self._model = CLIPModel.from_pretrained(
            self._repo_id,
            cache_dir=hub_cache,
            local_files_only=local_only,
        )
        self._model = self._model.to(dev)
        self._model.eval()

    def unload(self) -> None:
        """Drop CLIP model and processor references."""
        if self._model is not None and hasattr(self._model, "to"):
            self._model.to(torch.device("cpu"))
        self._model = None
        self._processor = None
        self._device = None

    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """Return L2-normalized CLIP image embeddings on CPU with shape (N, D)."""
        if not images:
            return torch.empty((0, 0), dtype=torch.float32)
        self._ensure_loaded()
        inputs = self._processor(images=[im.convert("RGB") for im in images], return_tensors="pt")
        moved = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in dict(inputs).items()}
        with torch.inference_mode():
            raw = self._model.get_image_features(**moved)
            feats = _unwrap_features(raw).detach().float().cpu()
        return _l2_normalize(feats)

    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Return L2-normalized CLIP text embeddings on CPU with shape (M, D)."""
        if not texts:
            return torch.empty((0, 0), dtype=torch.float32)
        self._ensure_loaded()
        inputs = self._processor(text=texts, padding=True, truncation=True, return_tensors="pt")
        moved = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in dict(inputs).items()}
        with torch.inference_mode():
            raw = self._model.get_text_features(**moved)
            feats = _unwrap_features(raw).detach().float().cpu()
        return _l2_normalize(feats)

    def clip_text_image_score(self, image: Image.Image, prompt: str) -> float:
        """Cosine similarity between a single image and prompt."""
        img_emb = self.encode_images([image])
        txt_emb = self.encode_texts([prompt])
        return float((img_emb @ txt_emb.T).squeeze())

    def clip_embedding_diversity(self, images: list[Image.Image]) -> float:
        """Mean pairwise cosine distance (1 - cos) across images (0.0 if < 2)."""
        if len(images) < MIN_IMAGES_FOR_PAIRWISE:
            return 0.0
        emb = self.encode_images(images)
        sim = emb @ emb.T
        n = emb.shape[0]
        triu_idx = torch.triu_indices(n, n, offset=1)
        pair_sims = sim[triu_idx[0], triu_idx[1]]
        return float((1.0 - pair_sims).mean())

    def clip_neighbor_smoothness(self, images: list[Image.Image]) -> list[float]:
        """Adjacent-frame cosine similarity [cos(e_i, e_{i+1})] for interpolation strips."""
        if len(images) < MIN_IMAGES_FOR_PAIRWISE:
            return []
        emb = self.encode_images(images)
        sims = (emb[:-1] * emb[1:]).sum(dim=-1)
        return [float(x) for x in sims.tolist()]

    def clip_attribute_scores(
        self,
        image: Image.Image,
        sub_prompts: list[str],
    ) -> dict[str, float]:
        """Compute per-attribute CLIP cosine similarities for multi-object binding checks."""
        cleaned = [p.strip() for p in sub_prompts if p.strip()]
        if not cleaned:
            return {}
        img_emb = self.encode_images([image])
        txt_emb = self.encode_texts(cleaned)
        sims = (img_emb @ txt_emb.T).squeeze(0).tolist()
        if isinstance(sims, float):
            sims = [sims]
        return {prompt: float(score) for prompt, score in zip(cleaned, sims, strict=True)}
