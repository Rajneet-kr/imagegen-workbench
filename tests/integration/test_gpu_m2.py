"""GPU integration tests for Milestone 2 (requires RTX 4060 + cached weights)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from imagegen.contracts import Category, GenerationRequest, ModelId, ProfileId, SchedulerId
from imagegen.manager import ModelManager, build_default_loaders, build_vram_estimates
from imagegen.services import SynthesisService
from imagegen.settings import load_models_registry, load_profiles, load_settings
from imagegen.storage import Database, JsonlMirror, RunRepo, TelemetryRepo

MIB = 1024.0 * 1024.0
LEAK_TOLERANCE_MIB = 150.0
SDXL_PEAK_CEILING_MIB = 7200.0


def _build_gpu_stack(tmp_path: Path) -> tuple[ModelManager, SynthesisService]:
    settings = load_settings(Path("configs/settings.yaml"))
    registry = load_models_registry(Path("configs/models.yaml"))
    profiles = load_profiles(Path("configs/profiles.yaml"))

    db = Database(tmp_path / "gpu_m2.db")
    db.migrate()
    loaders = build_default_loaders(settings, registry, profiles)
    mgr = ModelManager(
        loaders=loaders,
        vram_estimates=build_vram_estimates(registry),
        safety_margin_mib=settings.vram.safety_margin_mib,
        leak_tolerance_mib=settings.vram.leak_tolerance_mib,
    )
    svc = SynthesisService(
        manager=mgr,
        run_repo=RunRepo(db),
        telemetry_repo=TelemetryRepo(db),
        jsonl_mirror=JsonlMirror(tmp_path / "logs"),
        artifacts_dir=tmp_path / "artifacts",
    )
    return mgr, svc


@pytest.mark.gpu
def test_gpu_one_step_smoke_all_models(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    mgr, svc = _build_gpu_stack(tmp_path)
    cases = [
        GenerationRequest(
            request_id="gpu-sd15",
            category=Category.ARCHITECTURE,
            model_id=ModelId.SD15,
            profile=ProfileId.P2,
            prompt="a marble atrium",
            steps=2,
            scheduler=SchedulerId.DDIM,
            width=256,
            height=256,
        ),
        GenerationRequest(
            request_id="gpu-sdxl",
            category=Category.PORTRAIT,
            model_id=ModelId.SDXL_TURBO,
            profile=ProfileId.P3,
            prompt="studio portrait of a craftsman",
            steps=1,
            cfg=0.0,
            width=512,
            height=512,
        ),
        GenerationRequest(
            request_id="gpu-biggan",
            category=Category.WILDLIFE_LANDSCAPE,
            model_id=ModelId.BIGGAN_DEEP_256,
            profile=ProfileId.P1,
            imagenet_class="tiger",
            truncation=0.5,
        ),
        GenerationRequest(
            request_id="gpu-vae",
            category=Category.ARCHITECTURE,
            model_id=ModelId.VAE_SD15,
            profile=ProfileId.P2,
            width=256,
            height=256,
        ),
    ]

    try:
        for req in cases:
            res = svc.generate(req)
            assert res.status == "ok", f"{req.model_id} failed: {res.error}"
            assert len(res.image_paths) == 1
            assert res.telemetry is not None
            assert res.telemetry.wall_ms > 0.0
            with Image.open(res.image_paths[0]) as img:
                arr = np.asarray(img)
                assert arr.ndim == 3 and arr.shape[2] == 3
                assert np.isfinite(arr).all()
                assert float(arr.std()) > 0.5
            if req.model_id == ModelId.SDXL_TURBO:
                assert res.telemetry.nvml_used_peak_mib < SDXL_PEAK_CEILING_MIB
    finally:
        mgr.evict()


@pytest.mark.gpu
def test_gpu_vram_leak_loop_per_model(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    mgr, svc = _build_gpu_stack(tmp_path)
    requests = [
        GenerationRequest(
            request_id="leak-vae",
            category=Category.ARCHITECTURE,
            model_id=ModelId.VAE_SD15,
            profile=ProfileId.P2,
            width=256,
            height=256,
        ),
        GenerationRequest(
            request_id="leak-biggan",
            category=Category.WILDLIFE_LANDSCAPE,
            model_id=ModelId.BIGGAN_DEEP_256,
            profile=ProfileId.P1,
            imagenet_class="tiger",
        ),
        GenerationRequest(
            request_id="leak-sd15",
            category=Category.ARCHITECTURE,
            model_id=ModelId.SD15,
            profile=ProfileId.P2,
            prompt="a library",
            steps=1,
            width=256,
            height=256,
        ),
        GenerationRequest(
            request_id="leak-sdxl",
            category=Category.PORTRAIT,
            model_id=ModelId.SDXL_TURBO,
            profile=ProfileId.P3,
            prompt="a portrait",
            steps=1,
            cfg=0.0,
            width=512,
            height=512,
        ),
    ]

    try:
        # Warm CUDA/cuBLAS context once before baseline
        with mgr.lease(ModelId.BIGGAN_DEEP_256, ProfileId.P1):
            pass
        mgr.evict()
        baseline_mib = torch.cuda.memory_allocated() / MIB

        for req in requests:
            for idx in range(3):
                run_req = req.model_copy(update={"request_id": f"{req.request_id}-{idx}"})
                res = svc.generate(run_req)
                assert res.status == "ok", f"{run_req.request_id} failed: {res.error}"
                mgr.evict()
                post_mib = torch.cuda.memory_allocated() / MIB
                assert post_mib - baseline_mib <= LEAK_TOLERANCE_MIB, (
                    f"VRAM leak on {req.model_id}: post={post_mib:.1f} vs base={baseline_mib:.1f}"
                )
    finally:
        mgr.evict()


@pytest.mark.gpu
def test_gpu_model_swap_sequence(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    mgr, svc = _build_gpu_stack(tmp_path)
    seq = [
        ("swap-1", ModelId.SD15, ProfileId.P2, 256, 2),
        ("swap-2", ModelId.SDXL_TURBO, ProfileId.P3, 512, 1),
        ("swap-3", ModelId.BIGGAN_DEEP_256, ProfileId.P1, 256, 1),
        ("swap-4", ModelId.SD15, ProfileId.P2, 256, 2),
    ]
    try:
        for rid, mid, prof, res_px, steps in seq:
            req = GenerationRequest(
                request_id=rid,
                category=Category.ARCHITECTURE,
                model_id=mid,
                profile=prof,
                prompt="modern building",
                imagenet_class="palace",
                steps=steps,
                cfg=0.0 if mid == ModelId.SDXL_TURBO else 7.5,
                width=res_px,
                height=res_px,
            )
            res = svc.generate(req)
            assert res.status == "ok", f"Swap {rid} failed: {res.error}"
            st = mgr.status()
            assert st.model_id == mid
    finally:
        mgr.evict()
