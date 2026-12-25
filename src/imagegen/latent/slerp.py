"""Spherical linear interpolation (SLERP) with near-parallel LERP fallback."""

from __future__ import annotations

import torch

ZERO_NORM_EPS = 1e-8
DEFAULT_DOT_THRESHOLD = 0.9995
MIN_SLERP_STEPS = 2


def lerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    """Linearly interpolate between two tensors of identical shape."""
    return (1.0 - t) * v0 + t * v1


def slerp(
    v0: torch.Tensor,
    v1: torch.Tensor,
    t: float,
    *,
    dot_threshold: float = DEFAULT_DOT_THRESHOLD,
) -> torch.Tensor:
    """Spherical linear interpolation between tensors of arbitrary identical shape."""
    if v0.shape != v1.shape:
        raise ValueError(f"Shape mismatch in slerp: {v0.shape} vs {v1.shape}")
    if t <= 0.0:
        return v0.clone()
    if t >= 1.0:
        return v1.clone()

    orig_dtype = v0.dtype
    orig_shape = v0.shape
    v0_flat = v0.reshape(-1).to(torch.float64)
    v1_flat = v1.reshape(-1).to(torch.float64)

    n0 = torch.linalg.norm(v0_flat)
    n1 = torch.linalg.norm(v1_flat)
    if float(n0) < ZERO_NORM_EPS or float(n1) < ZERO_NORM_EPS:
        return lerp(v0, v1, t)

    u0 = v0_flat / n0
    u1 = v1_flat / n1
    dot = float(torch.clamp(torch.dot(u0, u1), -1.0, 1.0))

    if abs(dot) > dot_threshold:
        return lerp(v0, v1, t)

    theta_0 = torch.acos(torch.tensor(dot, dtype=torch.float64, device=v0.device))
    sin_theta_0 = torch.sin(theta_0)
    if abs(float(sin_theta_0)) < ZERO_NORM_EPS:
        return lerp(v0, v1, t)

    theta_t = theta_0 * float(t)
    sin_theta_t = torch.sin(theta_t)
    s0 = torch.cos(theta_t) - dot * sin_theta_t / sin_theta_0
    s1 = sin_theta_t / sin_theta_0

    out = s0 * v0_flat + s1 * v1_flat
    return out.reshape(orig_shape).to(dtype=orig_dtype)


def slerp_sequence(
    v0: torch.Tensor,
    v1: torch.Tensor,
    n_steps: int,
    *,
    dot_threshold: float = DEFAULT_DOT_THRESHOLD,
) -> list[torch.Tensor]:
    """Generate n_steps SLERP points between v0 (t=0) and v1 (t=1)."""
    if n_steps < MIN_SLERP_STEPS:
        raise ValueError("n_steps must be >= 2")
    ts = [idx / (n_steps - 1) for idx in range(n_steps)]
    return [slerp(v0, v1, t, dot_threshold=dot_threshold) for t in ts]
