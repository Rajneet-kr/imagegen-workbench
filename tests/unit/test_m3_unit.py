"""Unit tests for Milestone 3: latent ops, metrics, CLIP, Arena/Latent services, Tabs 2-3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from imagegen.contracts import (
    AppliedProfile,
    Category,
    DiffusionInterpRequest,
    ModelId,
    ProfileId,
    SchedulerId,
)
from imagegen.engines import BigGanEngine, SD15Engine, SdxlTurboEngine, VaeEngine
from imagegen.latent import (
    compute_latent_facts,
    inject_gaussian_noise,
    render_difference_heatmap,
    render_latent_channel_grid,
    render_latent_histogram_fig,
    slerp,
)
from imagegen.manager import ManagerBackends, ModelManager
from imagegen.metrics import (
    ClipScorer,
    color_entropy,
    compute_psnr,
    compute_ssim,
    laplacian_variance,
    resolve_clip_device,
)
from imagegen.services import (
    ArenaService,
    LatentService,
    SynthesisService,
    WorkbenchServices,
)
from imagegen.settings import load_categories, load_models_registry, load_settings
from imagegen.storage import Database, JsonlMirror, RunRepo, TelemetryRepo
from imagegen.ui.app import build_app
from tests.fixtures import (
    FakeBigGAN,
    FakeCuda,
    FakeDiffusionPipeline,
    FakeNvml,
    FakeVAE,
)


class _MockClipProcessor:
    def __call__(self, *, images: Any = None, text: Any = None, **_kwargs: Any) -> dict[str, Any]:
        if images is not None:
            # Encode mean RGB of each image into a 3D tensor so distinct colors -> distinct vectors
            vecs = []
            for im in images:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                mean_rgb = arr.mean(axis=(0, 1)) + 0.05
                vecs.append(mean_rgb)
            return {"pixel_values": torch.tensor(np.stack(vecs), dtype=torch.float32)}
        if text is not None:
            return {"input_ids": torch.ones((len(text), 3), dtype=torch.float32)}
        return {}


class _MockClipModel:
    def to(self, _device: torch.device) -> _MockClipModel:
        return self

    def eval(self) -> None:
        pass

    def get_image_features(self, *, pixel_values: torch.Tensor) -> torch.Tensor:
        return pixel_values

    def get_text_features(self, *, input_ids: torch.Tensor) -> torch.Tensor:
        b = input_ids.shape[0]
        return torch.tensor([[1.0, 0.2, 0.2]] * b, dtype=torch.float32)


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


def _fake_services(tmp_path: Path) -> WorkbenchServices:
    settings = load_settings(Path("configs/settings.yaml"))
    reg = load_models_registry(Path("configs/models.yaml"))
    categories = load_categories(Path("configs/categories.yaml"))
    db = Database(tmp_path / "m3.db")
    db.migrate()
    run_repo = RunRepo(db)
    tel_repo = TelemetryRepo(db)
    mirror = JsonlMirror(tmp_path / "logs")
    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=7500.0)

    loaders = {
        ModelId.VAE_SD15: lambda p: VaeEngine(ModelId.VAE_SD15, FakeVAE(), _applied(p)),
        ModelId.VAE_SDXL_FIX: lambda p: VaeEngine(ModelId.VAE_SDXL_FIX, FakeVAE(), _applied(p)),
        ModelId.BIGGAN_DEEP_256: lambda p: BigGanEngine(
            FakeBigGAN(), _applied(p), models_registry=reg
        ),
        ModelId.SD15: lambda p: SD15Engine(FakeDiffusionPipeline(), _applied(p)),
        ModelId.SDXL_TURBO: lambda p: SdxlTurboEngine(
            FakeDiffusionPipeline(), _applied(p), offload_active=True
        ),
    }
    mgr = ModelManager(
        loaders=loaders,
        backends=ManagerBackends(nvml=nvml, cuda_cleanup=cuda, cuda_memory=cuda),
    )
    synth = SynthesisService(
        manager=mgr,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=mirror,
        artifacts_dir=tmp_path / "artifacts",
    )
    clip = ClipScorer(
        nvml_backend=nvml,
        model=_MockClipModel(),
        processor=_MockClipProcessor(),
    )
    arena = ArenaService(
        manager=mgr,
        synthesis=synth,
        clip_scorer=clip,
        run_repo=run_repo,
        telemetry_repo=tel_repo,
        jsonl_mirror=mirror,
        artifacts_dir=tmp_path / "artifacts",
        categories=categories,
        models_registry=reg,
    )
    latent = LatentService(manager=mgr, clip_scorer=clip, models_registry=reg)
    return WorkbenchServices(
        settings=settings,
        models_registry=reg,
        categories=categories,
        manager=mgr,
        synthesis=synth,
        arena=arena,
        latent=latent,
    )


def test_slerp_endpoints_constant_norm_and_near_parallel_fallback() -> None:
    v0 = torch.tensor([[3.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    v1 = torch.tensor([[0.0, 3.0, 0.0, 0.0]], dtype=torch.float32)
    assert torch.allclose(slerp(v0, v1, 0.0), v0)
    assert torch.allclose(slerp(v0, v1, 1.0), v1)

    for t in (0.2, 0.5, 0.8):
        mid = slerp(v0, v1, t)
        assert float(torch.linalg.norm(mid)) == pytest.approx(3.0, abs=1e-4)

    # Near-parallel fallback to lerp
    near = torch.tensor([[3.0, 1e-5, 0.0, 0.0]], dtype=torch.float32)
    out = slerp(v0, near, 0.5)
    assert torch.allclose(out, 0.5 * (v0 + near), atol=1e-6)


def test_vae_ops_compression_ratio_noise_and_visuals() -> None:
    latents = torch.randn(1, 4, 64, 64)
    facts = compute_latent_facts(latents, (512, 512))
    assert facts.pixel_values == 786_432
    assert facts.latent_values == 16_384
    assert facts.compression_ratio == 48.0
    assert facts.ratio_label == "48:1"

    noisy = inject_gaussian_noise(latents, 0.5, seed=7)
    assert noisy.shape == latents.shape
    assert not torch.allclose(noisy, latents)
    assert torch.allclose(inject_gaussian_noise(latents, 0.0), latents)

    grid = render_latent_channel_grid(latents, tile_size=32)
    assert grid.size == (64, 64)

    fig = render_latent_histogram_fig(latents)
    plt.close(fig)

    a = Image.new("RGB", (64, 64), color=(10, 20, 30))
    b = Image.new("RGB", (64, 64), color=(40, 50, 60))
    hm = render_difference_heatmap(a, b)
    assert hm.size == (64, 64)


def test_reconstruction_and_proxy_metrics() -> None:
    rng = np.random.default_rng(0)
    arr_sharp = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    sharp = Image.fromarray(arr_sharp, mode="RGB")
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=3))
    flat = Image.new("RGB", (128, 128), color=(120, 120, 120))

    assert compute_ssim(sharp, sharp) == 1.0
    assert compute_psnr(sharp, sharp) == float("inf")
    assert compute_ssim(sharp, blurred) < 1.0
    assert compute_psnr(sharp, blurred) < 50.0

    assert laplacian_variance(blurred) < laplacian_variance(sharp)
    assert color_entropy(flat) == pytest.approx(0.0, abs=1e-6)
    assert color_entropy(sharp) > 7.0


def test_clip_scorer_device_policy_and_metrics() -> None:
    low_nvml = FakeNvml(free_mib=512.0)
    high_nvml = FakeNvml(free_mib=2048.0)
    assert (
        resolve_clip_device(
            min_headroom_mib=1024.0, nvml_backend=low_nvml, cuda_available=True
        ).type
        == "cpu"
    )
    assert (
        resolve_clip_device(
            min_headroom_mib=1024.0, nvml_backend=high_nvml, cuda_available=False
        ).type
        == "cpu"
    )
    assert (
        resolve_clip_device(
            min_headroom_mib=1024.0, nvml_backend=high_nvml, cuda_available=True
        ).type
        == "cuda"
    )

    scorer = ClipScorer(
        nvml_backend=low_nvml,
        model=_MockClipModel(),
        processor=_MockClipProcessor(),
    )
    red = Image.new("RGB", (32, 32), color=(240, 20, 20))
    green = Image.new("RGB", (32, 32), color=(20, 240, 20))
    blue = Image.new("RGB", (32, 32), color=(20, 20, 240))

    score = scorer.clip_text_image_score(red, "a red cube")
    assert 0.0 <= score <= 1.0
    assert scorer.clip_embedding_diversity([red, red]) == pytest.approx(0.0, abs=1e-5)
    assert scorer.clip_embedding_diversity([red, green, blue]) > 0.1
    smooth = scorer.clip_neighbor_smoothness([red, red, green])
    assert len(smooth) == 2
    assert smooth[0] > smooth[1]


def test_arena_and_latent_services_with_fakes(tmp_path: Path) -> None:
    services = _fake_services(tmp_path)
    assert services.arena is not None
    assert services.latent is not None

    arena_out = services.arena.run(
        category=Category.ARCHITECTURE,
        prompt="symmetrical marble atrium",
        imagenet_class="palace",
        seed=42,
        models=[ModelId.SD15, ModelId.BIGGAN_DEEP_256, ModelId.VAE_SD15],
        use_sd15_as_vae_ref=True,
        sd15_steps=2,
    )
    assert len(arena_out.columns) == 3
    vae_col = next(c for c in arena_out.columns if c.model_id == ModelId.VAE_SD15)
    assert len(vae_col.images) == 3  # (a) recon, (b) prior z~N(0,I), (c) noisy
    assert set(arena_out.table["model"]) == {"sd15", "biggan_deep_256", "vae_sd15"}

    sample = Image.new("RGB", (256, 256), color=(80, 140, 200))
    rt = services.latent.vae_roundtrip(sample, model_id=ModelId.VAE_SD15)
    plt.close(rt.histogram_fig)
    assert rt.facts.ratio_label == "48:1"

    sw = services.latent.vae_noise_sweep(sample)
    plt.close(sw.curve_fig)
    assert len(sw.strip) == 8
    assert len(sw.table) == 8

    slerp_out = services.latent.vae_slerp(sample, sample, n_steps=4)
    assert len(slerp_out.strip) == 4

    gan_sw = services.latent.gan_truncation_sweep("tiger", psi_steps=3, diversity_seeds=2)
    plt.close(gan_sw.curve_fig)
    assert len(gan_sw.strip) == 3
    assert len(services.latent.gan_seed_interp("tiger", n_interp=3)) == 3
    assert len(services.latent.gan_class_interp("tiger", "palace", n_interp=3)) == 3

    diff_req = DiffusionInterpRequest(
        request_id="d1",
        prompt="a mountain lake",
        n_steps_interp=3,
        steps=2,
        width=256,
        height=256,
    )
    ddim_out, euler_out = services.latent.diffusion_compare_ddim_vs_euler(diff_req)
    assert len(ddim_out.strip) == 3
    assert ddim_out.scheduler == SchedulerId.DDIM
    assert euler_out.scheduler == SchedulerId.EULER_A

    cfg_out = services.latent.diffusion_cfg_sweep(
        "a mountain lake", steps=2, cfg_values=[1.0, 7.5], width=256, height=256
    )
    assert len(cfg_out.strip) == 2


def test_ui_tabs_2_and_3_construct_and_match_arities(tmp_path: Path) -> None:
    services = _fake_services(tmp_path)
    demo = build_app(services)
    assert isinstance(demo, gr.Blocks)

    tab2 = demo._imagegen_tab2  # type: ignore[attr-defined]
    cat_upd = tab2["on_category_change"](Category.TYPOGRAPHY.value)
    assert len(cat_upd) == 3

    arena_frames = list(
        tab2["on_run_arena"](
            Category.ARCHITECTURE.value,
            "a modern atrium",
            "palace",
            42,
            [ModelId.VAE_SD15.value, ModelId.BIGGAN_DEEP_256.value],
            None,
            False,
            2,
            7.5,
            0.6,
            True,
        )
    )
    assert len(arena_frames) == 2
    assert len(arena_frames[-1]) == len(tab2["run_outputs"])
    assert len(arena_frames[-1][0]) == 3  # 3-panel honest VAE

    tab3 = demo._imagegen_tab3  # type: ignore[attr-defined]
    vae_rt_out = tab3["vae"]["on_vae_roundtrip"](
        Image.new("RGB", (256, 256)), ModelId.VAE_SD15.value, True, 0.0, 42
    )
    assert len(vae_rt_out) == len(tab3["vae"]["rt_outputs"])
    plt.close("all")

    vae_sl_out = tab3["vae"]["on_vae_slerp"](
        Image.new("RGB", (256, 256)),
        Image.new("RGB", (256, 256)),
        ModelId.VAE_SD15.value,
        0.5,
        3,
        42,
    )
    assert len(vae_sl_out) == len(tab3["vae"]["slerp_outputs"])

    gan_out = tab3["gan"]["on_gan_explore"]("tiger", "palace", 42, 1234, 0.2, 1.0, 3, 3)
    assert len(gan_out) == len(tab3["gan"]["gan_outputs"])
    plt.close("all")

    diff_out = tab3["diffusion"]["on_diff_interp"](
        "a mountain lake", 42, 1234, 3, SchedulerId.DDIM.value, 2, 7.5, False
    )
    assert len(diff_out) == len(tab3["diffusion"]["interp_outputs"])

    cfg_out = tab3["diffusion"]["on_cfg_sweep"]("a mountain lake", 42, SchedulerId.DDIM.value, 2)
    assert len(cfg_out) == len(tab3["diffusion"]["cfg_outputs"])
