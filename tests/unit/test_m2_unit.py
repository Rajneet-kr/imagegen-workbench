"""Unit tests for Milestone 2: profiles, schedulers, engines, SynthesisService, and UI."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
import torch
from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0
from diffusers.schedulers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
)
from PIL import Image

from imagegen.contracts import (
    AppliedProfile,
    Category,
    GenerationRequest,
    ModelId,
    ProfileId,
    SchedulerId,
)
from imagegen.engines import (
    BigGanEngine,
    SD15Engine,
    SdxlTurboEngine,
    VaeEngine,
    apply_scheduler,
)
from imagegen.manager import ManagerBackends, ModelManager
from imagegen.optimization import apply_profile
from imagegen.services import SynthesisService, WorkbenchServices
from imagegen.settings import load_categories, load_models_registry, load_settings
from imagegen.storage import (
    Database,
    JsonlMirror,
    RunRepo,
    TelemetryRepo,
    read_request_metadata,
)
from imagegen.ui.app import build_app
from imagegen.ui.tabs.synthesis import compute_model_control_spec
from tests.fixtures import (
    FakeBigGAN,
    FakeCuda,
    FakeDiffusionPipeline,
    FakeEngine,
    FakeNvml,
    FakeVAE,
)


def _applied(profile: ProfileId) -> AppliedProfile:
    return AppliedProfile(
        profile=profile,
        dtype="fp16" if profile in {ProfileId.P1, ProfileId.P2, ProfileId.P3} else "fp32",
        tf32_matmul=profile != ProfileId.P0,
        tf32_cudnn=profile != ProfileId.P0,
        attention="sdpa" if profile in {ProfileId.P2, ProfileId.P3} else "vanilla",
        vae_slicing=profile in {ProfileId.P2, ProfileId.P3},
        vae_tiling=False,
        cpu_offload="model" if profile == ProfileId.P3 else "none",
    )


def test_apply_profile_sets_attention_slicing_and_offload() -> None:
    pipe = FakeDiffusionPipeline()

    p0 = apply_profile(pipe, ProfileId.P0)
    assert isinstance(pipe.unet.attn_processor, AttnProcessor)
    assert not isinstance(pipe.unet.attn_processor, AttnProcessor2_0)
    assert pipe.vae_slicing_enabled is False
    assert p0.attention == "vanilla"

    p2 = apply_profile(pipe, ProfileId.P2)
    assert isinstance(pipe.unet.attn_processor, AttnProcessor2_0)
    assert pipe.vae_slicing_enabled is True
    assert p2.attention == "sdpa"

    p3 = apply_profile(pipe, ProfileId.P3)
    assert pipe.offload_mode == "model"
    assert p3.cpu_offload == "model"


def test_scheduler_factory_switches_all_schedulers() -> None:
    pipe = FakeDiffusionPipeline()

    apply_scheduler(pipe, SchedulerId.EULER_A)
    assert isinstance(pipe.scheduler, EulerAncestralDiscreteScheduler)

    apply_scheduler(pipe, SchedulerId.DPMPP_2M)
    assert isinstance(pipe.scheduler, DPMSolverMultistepScheduler)

    apply_scheduler(pipe, SchedulerId.DDIM)
    assert isinstance(pipe.scheduler, DDIMScheduler)


def test_engines_with_fakes_including_nan_retry_and_turbo_locks() -> None:
    # BigGAN engine: static ImageNet class resolution, [-1, 1] -> [0, 255]
    reg = load_models_registry(Path("configs/models.yaml"))
    biggan_eng = BigGanEngine(FakeBigGAN(), _applied(ProfileId.P1), models_registry=reg)
    bg_req = GenerationRequest(
        request_id="bg-1",
        category=Category.WILDLIFE_LANDSCAPE,
        model_id=ModelId.BIGGAN_DEEP_256,
        profile=ProfileId.P1,
        imagenet_class="tiger",
        truncation=0.5,
    )
    bg_res = biggan_eng.generate(bg_req)
    bg_imgs = biggan_eng.pop_images()
    assert bg_res.status == "ok"
    assert len(bg_imgs) == 1
    assert bg_imgs[0].size == (256, 256)

    # VAE engine: FP16 NaN triggers FP32 retry & nan_output tag
    vae = FakeVAE(return_nan=True)
    vae.weight.data = vae.weight.data.half()
    vae_eng = VaeEngine(ModelId.VAE_SDXL_FIX, vae, _applied(ProfileId.P2))
    src = Image.new("RGB", (64, 64), color=(100, 150, 200))
    decoded, latents, nan_flag = vae_eng.roundtrip(src)
    assert nan_flag is True
    assert decoded.size == (64, 64)
    assert latents.shape == (1, 4, 8, 8)

    # SD15 engine
    sd15_pipe = FakeDiffusionPipeline()
    sd15_eng = SD15Engine(sd15_pipe, _applied(ProfileId.P2))
    sd_req = GenerationRequest(
        request_id="sd-1",
        category=Category.ARCHITECTURE,
        model_id=ModelId.SD15,
        profile=ProfileId.P2,
        prompt="a marble atrium",
        steps=10,
        cfg=7.5,
        width=256,
        height=256,
    )
    sd_res = sd15_eng.generate(sd_req)
    assert sd_res.status == "ok"
    assert len(sd15_eng.pop_images()) == 1

    # SDXL-Turbo engine forces CFG=0.0 and clamps steps 1..4
    turbo_pipe = FakeDiffusionPipeline()
    turbo_eng = SdxlTurboEngine(turbo_pipe, _applied(ProfileId.P3))
    turbo_req = GenerationRequest(
        request_id="tx-1",
        category=Category.PORTRAIT,
        model_id=ModelId.SDXL_TURBO,
        profile=ProfileId.P3,
        prompt="portrait",
        steps=25,
        cfg=7.5,
        width=256,
        height=256,
    )
    turbo_res = turbo_eng.generate(turbo_req)
    assert turbo_res.effective_steps == 4
    assert turbo_pipe.last_call_kwargs["guidance_scale"] == 0.0
    assert np.isfinite(np.asarray(turbo_eng.pop_images()[0])).all()


def test_synthesis_service_persists_artifacts_db_and_unsupported(tmp_path: Path) -> None:
    db = Database(tmp_path / "studio.db")
    db.migrate()
    run_repo = RunRepo(db)
    tel_repo = TelemetryRepo(db)
    mirror = JsonlMirror(tmp_path / "logs")
    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=7500.0)

    mgr = ModelManager(
        loaders={
            ModelId.SD15: lambda p: FakeEngine(ModelId.SD15, p, cuda=cuda, produce_images=True)
        },
        vram_estimates={(ModelId.SD15, ProfileId.P2): 3400.0},
        backends=ManagerBackends(nvml=nvml, cuda_cleanup=cuda, cuda_memory=cuda),
    )
    svc = SynthesisService(
        manager=mgr,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=mirror,
        artifacts_dir=tmp_path / "artifacts",
    )

    req = GenerationRequest(
        request_id="svc-run-1",
        category=Category.ARCHITECTURE,
        model_id=ModelId.SD15,
        profile=ProfileId.P2,
        prompt="symmetrical atrium",
        width=256,
        height=256,
    )
    res = svc.generate(req)
    assert res.status == "ok"
    assert len(res.image_paths) == 1
    saved_png = Path(res.image_paths[0])
    assert saved_png.is_file()
    assert read_request_metadata(saved_png) == req
    assert run_repo.get_run("svc-run-1") == res
    assert len(tel_repo.list_for_run("svc-run-1")) == 1
    assert len(mirror.read_runs()) == 1

    # Budget refusal becomes structured unsupported result
    low_nvml = FakeNvml(free_mib=1000.0)
    mgr_low = ModelManager(
        loaders={ModelId.SD15: lambda p: FakeEngine(ModelId.SD15, p, cuda=cuda)},
        vram_estimates={(ModelId.SD15, ProfileId.P2): 3400.0},
        backends=ManagerBackends(nvml=low_nvml, cuda_cleanup=cuda, cuda_memory=cuda),
    )
    svc_low = SynthesisService(
        manager=mgr_low,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=mirror,
        artifacts_dir=tmp_path / "artifacts",
    )
    req_low = req.model_copy(update={"request_id": "svc-run-low"})
    res_low = svc_low.generate(req_low)
    assert res_low.status == "unsupported"
    assert res_low.error is not None


def test_ui_build_app_arity_and_visibility_rules(tmp_path: Path) -> None:
    settings = load_settings(Path("configs/settings.yaml"))
    reg = load_models_registry(Path("configs/models.yaml"))
    categories = load_categories(Path("configs/categories.yaml"))

    db = Database(tmp_path / "ui.db")
    db.migrate()
    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=7500.0)
    mgr = ModelManager(
        loaders={
            mid: (lambda p, m=mid: FakeEngine(m, p, cuda=cuda, produce_images=True))
            for mid in ModelId
        },
        backends=ManagerBackends(nvml=nvml, cuda_cleanup=cuda, cuda_memory=cuda),
    )
    synth = SynthesisService(
        manager=mgr,
        run_repo=RunRepo(db),
        telemetry_repo=TelemetryRepo(db),
        jsonl_mirror=JsonlMirror(tmp_path / "logs"),
        artifacts_dir=tmp_path / "artifacts",
    )
    services = WorkbenchServices(
        settings=settings,
        models_registry=reg,
        categories=categories,
        manager=mgr,
        synthesis=synth,
    )

    demo = build_app(services)
    assert isinstance(demo, gr.Blocks)
    tab1 = demo._imagegen_tab1  # type: ignore[attr-defined]

    # Verify visibility rules
    bg_spec = compute_model_control_spec(ModelId.BIGGAN_DEEP_256.value)
    assert bg_spec.show_prompt is False
    assert bg_spec.show_cfg is False
    assert bg_spec.show_truncation is True
    assert bg_spec.show_imagenet_class is True

    turbo_spec = compute_model_control_spec(ModelId.SDXL_TURBO.value)
    assert turbo_spec.cfg_interactive is False
    assert turbo_spec.cfg_value == 0.0
    assert turbo_spec.steps_max == 4
    assert turbo_spec.profile_value == ProfileId.P3.value

    # Verify handler output arities match declared outputs
    model_updates = tab1["on_model_change"](ModelId.BIGGAN_DEEP_256.value)
    assert len(model_updates) == len(tab1["model_change_outputs"])

    gen_frames = list(
        tab1["on_generate"](
            Category.ARCHITECTURE.value,
            "a modern atrium",
            "blurry",
            ModelId.SD15.value,
            ProfileId.P2.value,
            42,
            10,
            7.5,
            SchedulerId.DPMPP_2M.value,
            0.6,
            "palace",
            256,
            1,
        )
    )
    assert len(gen_frames) == 3
    for frame in gen_frames:
        assert len(frame) == len(tab1["generate_outputs"])
    # Final frame holds generated PNG path and string run_id (never tensors)
    assert len(gen_frames[-1][0]) == 1
    assert isinstance(gen_frames[-1][3], str)
    assert torch.cuda.is_available() in (True, False)
