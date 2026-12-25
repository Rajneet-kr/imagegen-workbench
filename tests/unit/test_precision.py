"""Unit tests for precision_scope global flag restoration."""

from __future__ import annotations

import pytest
import torch

from imagegen.contracts import ProfileId
from imagegen.optimization.precision import precision_scope


def test_precision_scope_restores_flags_on_normal_exit() -> None:
    orig_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    orig_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    orig_prec = torch.get_float32_matmul_precision()

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        with precision_scope(ProfileId.P0):
            assert bool(torch.backends.cuda.matmul.allow_tf32) is False
            assert bool(torch.backends.cudnn.allow_tf32) is False
            assert torch.get_float32_matmul_precision() == "highest"

        assert bool(torch.backends.cuda.matmul.allow_tf32) is True
        assert bool(torch.backends.cudnn.allow_tf32) is True
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
        torch.set_float32_matmul_precision(orig_prec)


def test_precision_scope_restores_flags_on_exception() -> None:
    orig_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    orig_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    orig_prec = torch.get_float32_matmul_precision()

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        with pytest.raises(RuntimeError, match="boom"), precision_scope(ProfileId.P2):
            assert bool(torch.backends.cuda.matmul.allow_tf32) is True
            assert bool(torch.backends.cudnn.allow_tf32) is True
            assert torch.get_float32_matmul_precision() == "high"
            raise RuntimeError("boom")

        assert bool(torch.backends.cuda.matmul.allow_tf32) is False
        assert bool(torch.backends.cudnn.allow_tf32) is False
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
        torch.set_float32_matmul_precision(orig_prec)
