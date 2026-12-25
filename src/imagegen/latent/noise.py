"""Deterministic Gaussian noise sampling and latent std-scaled perturbation."""

from __future__ import annotations

import torch

MIN_STD_EPS = 1e-8


def sample_standard_normal(
    shape: tuple[int, ...],
    *,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample z ~ N(0, I) deterministically on CPU."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=dtype, device="cpu")


def inject_gaussian_noise(
    z: torch.Tensor,
    sigma: float,
    *,
    seed: int = 42,
) -> torch.Tensor:
    """Add deterministic Gaussian noise scaled to sigma * std(z)."""
    if sigma <= 0.0:
        return z.clone()
    eps = sample_standard_normal(tuple(z.shape), seed=seed, dtype=z.dtype).to(device=z.device)
    std_val = float(z.std())
    scale = std_val if std_val > MIN_STD_EPS else 1.0
    return z + float(sigma) * scale * eps
