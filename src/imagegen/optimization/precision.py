"""CUDA / PyTorch precision flag hygiene with guaranteed state restoration."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import torch

from imagegen.contracts import AppliedProfile, ProfileId

MatmulPrecision = Literal["highest", "high", "medium"]

_PROFILE_PRECISION_MAP: dict[ProfileId, tuple[bool, bool, MatmulPrecision]] = {
    ProfileId.P0: (False, False, "highest"),
    ProfileId.P1B: (True, True, "high"),
    ProfileId.P1: (True, True, "high"),
    ProfileId.P2: (True, True, "high"),
    ProfileId.P3: (True, True, "high"),
}


def resolve_precision_flags(
    profile: ProfileId | AppliedProfile,
) -> tuple[bool, bool, MatmulPrecision]:
    """Return (tf32_matmul, tf32_cudnn, matmul_precision) for a profile."""
    if isinstance(profile, AppliedProfile):
        matmul_prec: MatmulPrecision = "high" if profile.tf32_matmul else "highest"
        return profile.tf32_matmul, profile.tf32_cudnn, matmul_prec
    return _PROFILE_PRECISION_MAP[profile]


@contextmanager
def precision_scope(profile: ProfileId | AppliedProfile) -> Iterator[None]:
    """Set TF32 and float32 matmul precision for a run, restoring prior flags on exit."""
    tf32_matmul, tf32_cudnn, matmul_prec = resolve_precision_flags(profile)

    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    prev_matmul_prec = torch.get_float32_matmul_precision()

    torch.backends.cuda.matmul.allow_tf32 = tf32_matmul
    torch.backends.cudnn.allow_tf32 = tf32_cudnn
    torch.set_float32_matmul_precision(matmul_prec)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.set_float32_matmul_precision(prev_matmul_prec)
