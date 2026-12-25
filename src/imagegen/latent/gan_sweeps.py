"""Pure BigGAN truncation sweep and seed/class interpolation planners."""

from __future__ import annotations

import numpy as np
import torch
from pytorch_pretrained_biggan import one_hot_from_int, truncated_noise_sample

from imagegen.latent.slerp import slerp_sequence

BIGGAN_DIM_Z = 128
BIGGAN_NUM_CLASSES = 1000
MIN_INTERP_STEPS = 2


def plan_truncation_sweep(
    psi_min: float,
    psi_max: float,
    psi_steps: int,
    *,
    seed: int = 42,
    dim_z: int = BIGGAN_DIM_Z,
) -> tuple[list[float], np.ndarray]:
    """Return evenly spaced psi values and a shared unscaled truncated-normal base vector."""
    if psi_steps < MIN_INTERP_STEPS:
        raise ValueError("psi_steps must be >= 2")
    psi_vals = [float(x) for x in np.linspace(psi_min, psi_max, psi_steps)]
    # truncation=1.0 gives unscaled truncated normal in [-2, 2]; multiply by psi per point
    base_z = truncated_noise_sample(batch_size=1, dim_z=dim_z, truncation=1.0, seed=seed)
    return psi_vals, base_z


def build_seed_slerp_vectors(
    seed_a: int,
    seed_b: int,
    truncation: float,
    n_interp: int,
    *,
    dim_z: int = BIGGAN_DIM_Z,
) -> list[torch.Tensor]:
    """Build n_interp SLERP z-vectors between two seeds at fixed truncation psi."""
    z_a = torch.from_numpy(
        truncated_noise_sample(batch_size=1, dim_z=dim_z, truncation=truncation, seed=seed_a)
    )
    z_b = torch.from_numpy(
        truncated_noise_sample(batch_size=1, dim_z=dim_z, truncation=truncation, seed=seed_b)
    )
    return slerp_sequence(z_a, z_b, n_interp)


def build_class_lerp_vectors(
    class_idx_a: int,
    class_idx_b: int,
    n_interp: int,
    *,
    num_classes: int = BIGGAN_NUM_CLASSES,
) -> list[torch.Tensor]:
    """Build linear interpolation vectors between two one-hot ImageNet class vectors."""
    if n_interp < MIN_INTERP_STEPS:
        raise ValueError("n_interp must be >= 2")
    c_a = torch.from_numpy(one_hot_from_int(class_idx_a, batch_size=1))
    c_b = torch.from_numpy(one_hot_from_int(class_idx_b, batch_size=1))
    if c_a.shape[-1] != num_classes:
        raise ValueError(f"Expected {num_classes} classes, got {c_a.shape[-1]}")
    vectors: list[torch.Tensor] = []
    for idx in range(n_interp):
        t = idx / (n_interp - 1)
        vectors.append((1.0 - t) * c_a + t * c_b)
    return vectors
