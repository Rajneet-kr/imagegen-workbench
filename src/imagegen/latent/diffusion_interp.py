"""Deterministic initial-noise SLERP sequence planner for diffusion interpolation."""

from __future__ import annotations

import torch

from imagegen.latent.noise import sample_standard_normal
from imagegen.latent.slerp import slerp_sequence

DEFAULT_CFG_SWEEP = (1.0, 3.0, 5.0, 7.5, 10.0, 15.0)


def build_slerp_noise_latents(
    latent_shape: tuple[int, ...],
    seed_a: int,
    seed_b: int,
    n_steps: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> list[torch.Tensor]:
    """Generate SLERP sequence between initial x_T^a and x_T^b Gaussian latents."""
    x_a = sample_standard_normal(latent_shape, seed=seed_a, dtype=dtype)
    x_b = sample_standard_normal(latent_shape, seed=seed_b, dtype=dtype)
    return slerp_sequence(x_a, x_b, n_steps)


def cfg_sweep_values(values: list[float] | None = None) -> list[float]:
    """Return CFG guidance values for a deterministic sweep strip."""
    return list(values) if values is not None else list(DEFAULT_CFG_SWEEP)
