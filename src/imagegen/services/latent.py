"""Latent Space Explorer service backing Tab 3 (Autoencoder, GAN, Diffusion)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from PIL import Image
from pytorch_pretrained_biggan import one_hot_from_int, truncated_noise_sample

from imagegen.contracts import (
    Category,
    DiffusionInterpRequest,
    GenerationRequest,
    ModelId,
    ProfileId,
    SchedulerId,
)
from imagegen.latent import (
    LatentFacts,
    build_class_lerp_vectors,
    build_noise_sweep_df,
    build_seed_slerp_vectors,
    build_slerp_noise_latents,
    cfg_sweep_values,
    compute_latent_facts,
    inject_gaussian_noise,
    plan_truncation_sweep,
    render_difference_heatmap,
    render_latent_channel_grid,
    render_latent_histogram_fig,
    render_noise_sweep_fig,
    slerp,
    slerp_sequence,
)
from imagegen.manager import ModelManager
from imagegen.metrics import (
    ClipScorer,
    compute_psnr,
    compute_ssim,
    laplacian_variance,
)
from imagegen.optimization import precision_scope
from imagegen.settings import ModelsRegistry

DEFAULT_VAE_NOISE_SIGMAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
DEFAULT_DIVERSITY_SEEDS = 4


@dataclass(frozen=True)
class VaeRoundtripOutcome:
    """Outputs for Tab 3a single roundtrip inspection."""

    original: Image.Image
    reconstruction: Image.Image
    diff_heatmap: Image.Image
    channel_grid: Image.Image
    histogram_fig: Figure
    facts: LatentFacts
    psnr_db: float
    ssim: float
    nan_triggered: bool


@dataclass(frozen=True)
class VaeNoiseSweepOutcome:
    """Outputs for Tab 3a noise sigma sweep."""

    strip: list[tuple[Image.Image, str]]
    table: pd.DataFrame
    curve_fig: Figure


@dataclass(frozen=True)
class VaeSlerpOutcome:
    """Outputs for Tab 3a latent SLERP interpolation."""

    interpolated: Image.Image
    strip: list[tuple[Image.Image, str]]
    table: pd.DataFrame


@dataclass(frozen=True)
class GanSweepOutcome:
    """Outputs for Tab 3b BigGAN truncation sweep and diversity/fidelity curve."""

    strip: list[tuple[Image.Image, str]]
    table: pd.DataFrame
    curve_fig: Figure


@dataclass(frozen=True)
class DiffusionInterpOutcome:
    """Outputs for Tab 3c deterministic vs stochastic diffusion interpolation."""

    strip: list[tuple[Image.Image, str]]
    neighbor_similarities: list[float]
    mean_smoothness: float
    scheduler: SchedulerId


@dataclass(frozen=True)
class CfgSweepOutcome:
    """Outputs for Tab 3c CFG sweep strip."""

    strip: list[tuple[Image.Image, str]]
    table: pd.DataFrame


def default_sample_image(seed: int = 42, size: int = 512) -> Image.Image:
    """Create a deterministic geometric + gradient RGB sample when no image is uploaded."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    r = ((xx / max(1, size - 1)) * 255.0).astype(np.uint8)
    g = ((yy / max(1, size - 1)) * 255.0).astype(np.uint8)
    checker = (((xx // 32) + (yy // 32)) % 2) * 180
    b = np.clip(checker + rng.integers(0, 40, size=(size, size)), 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")


def _saturation_mean(img: Image.Image) -> float:
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    return float(hsv[:, :, 1].mean() / 255.0)


class LatentService:
    """Service layer for Tab 3 Latent Space Explorer (Autoencoder, GAN, Diffusion)."""

    def __init__(
        self,
        manager: ModelManager,
        clip_scorer: ClipScorer,
        models_registry: ModelsRegistry,
    ) -> None:
        self._manager = manager
        self._clip = clip_scorer
        self._registry = models_registry

    def vae_roundtrip(
        self,
        image: Image.Image | None,
        *,
        model_id: ModelId = ModelId.VAE_SD15,
        use_mean: bool = True,
        noise_sigma: float = 0.0,
        seed: int = 42,
    ) -> VaeRoundtripOutcome:
        """Encode and decode an image, returning recon, heatmap, channel grid, and stats."""
        src = image.convert("RGB") if image is not None else default_sample_image(seed)
        w = max(256, (src.width // 8) * 8)
        h = max(256, (src.height // 8) * 8)
        if (w, h) != src.size:
            src = src.resize((w, h), Image.Resampling.BILINEAR)

        with self._manager.lease(model_id, ProfileId.P2) as engine, precision_scope(ProfileId.P2):
            latents = engine.encode_latent(src, use_mean=use_mean, seed=seed)
            perturbed = inject_gaussian_noise(latents, noise_sigma, seed=seed)
            recon, nan_triggered = engine.decode_latent(perturbed)

        facts = compute_latent_facts(perturbed, src.size)
        heatmap = render_difference_heatmap(src, recon)
        ch_grid = render_latent_channel_grid(perturbed)
        hist_fig = render_latent_histogram_fig(perturbed)
        return VaeRoundtripOutcome(
            original=src,
            reconstruction=recon,
            diff_heatmap=heatmap,
            channel_grid=ch_grid,
            histogram_fig=hist_fig,
            facts=facts,
            psnr_db=compute_psnr(src, recon),
            ssim=compute_ssim(src, recon),
            nan_triggered=nan_triggered,
        )

    def vae_noise_sweep(
        self,
        image: Image.Image | None,
        *,
        model_id: ModelId = ModelId.VAE_SD15,
        sigmas: list[float] | None = None,
        use_mean: bool = True,
        seed: int = 42,
    ) -> VaeNoiseSweepOutcome:
        """Sweep latent Gaussian noise sigma and measure PSNR/SSIM decay."""
        src = image.convert("RGB") if image is not None else default_sample_image(seed)
        sigma_list = list(sigmas) if sigmas is not None else list(DEFAULT_VAE_NOISE_SIGMAS)

        strip: list[tuple[Image.Image, str]] = []
        psnrs: list[float] = []
        ssims: list[float] = []

        with self._manager.lease(model_id, ProfileId.P2) as engine, precision_scope(ProfileId.P2):
            base_z = engine.encode_latent(src, use_mean=use_mean, seed=seed)
            for sigma in sigma_list:
                z_noisy = inject_gaussian_noise(base_z, sigma, seed=seed)
                decoded, _ = engine.decode_latent(z_noisy)
                psnr_val = compute_psnr(src, decoded)
                ssim_val = compute_ssim(src, decoded)
                psnrs.append(psnr_val)
                ssims.append(ssim_val)
                strip.append((decoded, f"sigma={sigma:.2f} | SSIM={ssim_val:.3f}"))

        df = build_noise_sweep_df(sigma_list, psnrs, ssims)
        fig = render_noise_sweep_fig(df)
        return VaeNoiseSweepOutcome(strip=strip, table=df, curve_fig=fig)

    def vae_slerp(  # noqa: PLR0913
        self,
        image_a: Image.Image | None,
        image_b: Image.Image | None,
        *,
        model_id: ModelId = ModelId.VAE_SD15,
        slerp_t: float = 0.5,
        n_steps: int = 5,
        seed: int = 42,
    ) -> VaeSlerpOutcome:
        """SLERP between two image latents and annotate PSNR to both endpoints."""
        img_a = image_a.convert("RGB") if image_a is not None else default_sample_image(seed)
        img_b = (
            image_b.convert("RGB").resize(img_a.size, Image.Resampling.BILINEAR)
            if image_b is not None
            else default_sample_image(seed + 1)
        )

        strip: list[tuple[Image.Image, str]] = []
        rows: list[dict[str, float]] = []
        mid_img = img_a

        with self._manager.lease(model_id, ProfileId.P2) as engine, precision_scope(ProfileId.P2):
            z_a = engine.encode_latent(img_a, use_mean=True, seed=seed)
            z_b = engine.encode_latent(img_b, use_mean=True, seed=seed)
            seq = slerp_sequence(z_a, z_b, n_steps)
            for idx, z_t in enumerate(seq):
                t = idx / (n_steps - 1)
                dec, _ = engine.decode_latent(z_t)
                psnr_a = compute_psnr(img_a, dec)
                psnr_b = compute_psnr(img_b, dec)
                strip.append((dec, f"t={t:.2f} | PSNR_A={psnr_a:.1f} | PSNR_B={psnr_b:.1f}"))
                rows.append(
                    {"t": round(t, 3), "psnr_to_a": round(psnr_a, 2), "psnr_to_b": round(psnr_b, 2)}
                )

            z_mid = slerp(z_a, z_b, slerp_t)
            mid_img, _ = engine.decode_latent(z_mid)

        return VaeSlerpOutcome(interpolated=mid_img, strip=strip, table=pd.DataFrame(rows))

    def gan_truncation_sweep(  # noqa: PLR0913
        self,
        imagenet_class: str | int,
        *,
        seed: int = 42,
        psi_min: float = 0.2,
        psi_max: float = 1.0,
        psi_steps: int = 6,
        diversity_seeds: int = DEFAULT_DIVERSITY_SEEDS,
    ) -> GanSweepOutcome:
        """Sweep BigGAN truncation psi (same z) and plot diversity vs fidelity."""
        psi_vals, base_z = plan_truncation_sweep(psi_min, psi_max, psi_steps, seed=seed)
        class_idx = self._registry.resolve_biggan_class_index(imagenet_class)
        class_label = str(imagenet_class)
        c_tensor = torch.from_numpy(one_hot_from_int(class_idx, batch_size=1))

        extra_z_bases = [
            truncated_noise_sample(batch_size=1, dim_z=128, truncation=1.0, seed=seed + i)
            for i in range(max(2, diversity_seeds))
        ]

        strip: list[tuple[Image.Image, str]] = []
        rows: list[dict[str, float]] = []

        with (
            self._manager.lease(ModelId.BIGGAN_DEEP_256, ProfileId.P1) as engine,
            precision_scope(ProfileId.P1),
        ):
            for psi in psi_vals:
                z_vec = torch.from_numpy(base_z * psi)
                imgs, _ = engine.generate_from_vectors(z_vec, c_tensor, psi)
                primary = imgs[0]
                strip.append((primary, f"psi={psi:.2f}"))

                sample_imgs: list[Image.Image] = []
                for zb in extra_z_bases:
                    s_imgs, _ = engine.generate_from_vectors(
                        torch.from_numpy(zb * psi), c_tensor, psi
                    )
                    sample_imgs.append(s_imgs[0])

                diversity = self._clip.clip_embedding_diversity(sample_imgs)
                fidelity_clip = self._clip.clip_text_image_score(
                    primary, f"a photo of {class_label}"
                )
                sharpness = laplacian_variance(primary)
                rows.append(
                    {
                        "psi": round(psi, 3),
                        "diversity_clip_dist": round(diversity, 4),
                        "fidelity_clip_score": round(fidelity_clip, 4),
                        "sharpness_lapvar": round(sharpness, 2),
                    }
                )

        df = pd.DataFrame(rows)
        fig, ax1 = plt.subplots(figsize=(5.5, 3.4), dpi=130)
        ax1.plot(
            df["psi"], df["diversity_clip_dist"], marker="o", color="#2563eb", label="Diversity"
        )
        ax1.set_xlabel("Truncation psi")
        ax1.set_ylabel("CLIP Embedding Diversity", color="#2563eb")
        ax1.tick_params(axis="y", labelcolor="#2563eb")
        ax1.grid(alpha=0.25)

        ax2 = ax1.twinx()
        ax2.plot(
            df["psi"],
            df["fidelity_clip_score"],
            marker="s",
            linestyle="--",
            color="#10b981",
            label="Fidelity (CLIP)",
        )
        ax2.set_ylabel("CLIP Class Fidelity", color="#10b981")
        ax2.tick_params(axis="y", labelcolor="#10b981")
        ax1.set_title("BigGAN Truncation Trade-off: Diversity vs Fidelity")
        fig.tight_layout()
        return GanSweepOutcome(strip=strip, table=df, curve_fig=fig)

    def gan_seed_interp(
        self,
        imagenet_class: str | int,
        *,
        seed_a: int = 42,
        seed_b: int = 1234,
        truncation: float = 0.6,
        n_interp: int = 6,
    ) -> list[tuple[Image.Image, str]]:
        """SLERP in BigGAN z-space at fixed class and truncation."""
        class_idx = self._registry.resolve_biggan_class_index(imagenet_class)
        c_vec = torch.from_numpy(one_hot_from_int(class_idx, batch_size=1))
        z_vecs = build_seed_slerp_vectors(seed_a, seed_b, truncation, n_interp)

        strip: list[tuple[Image.Image, str]] = []
        with (
            self._manager.lease(ModelId.BIGGAN_DEEP_256, ProfileId.P1) as engine,
            precision_scope(ProfileId.P1),
        ):
            for idx, z_vec in enumerate(z_vecs):
                t = idx / (n_interp - 1)
                imgs, _ = engine.generate_from_vectors(z_vec, c_vec, truncation)
                strip.append((imgs[0], f"t={t:.2f}"))
        return strip

    def gan_class_interp(
        self,
        class_a: str | int,
        class_b: str | int,
        *,
        seed: int = 42,
        truncation: float = 0.6,
        n_interp: int = 6,
    ) -> list[tuple[Image.Image, str]]:
        """Linearly blend two one-hot BigGAN class vectors at fixed noise z."""
        idx_a = self._registry.resolve_biggan_class_index(class_a)
        idx_b = self._registry.resolve_biggan_class_index(class_b)
        z_vec = torch.from_numpy(
            truncated_noise_sample(batch_size=1, dim_z=128, truncation=truncation, seed=seed)
        )
        c_vecs = build_class_lerp_vectors(idx_a, idx_b, n_interp)

        strip: list[tuple[Image.Image, str]] = []
        with (
            self._manager.lease(ModelId.BIGGAN_DEEP_256, ProfileId.P1) as engine,
            precision_scope(ProfileId.P1),
        ):
            for idx, c_vec in enumerate(c_vecs):
                t = idx / (n_interp - 1)
                imgs, _ = engine.generate_from_vectors(z_vec, c_vec, truncation)
                strip.append((imgs[0], f"t={t:.2f} ({class_a}->{class_b})"))
        return strip

    def diffusion_interp(self, req: DiffusionInterpRequest) -> DiffusionInterpOutcome:
        """SLERP initial x_T noise latents and compute adjacent CLIP smoothness."""
        latent_shape = (1, 4, req.height // 8, req.width // 8)
        latents_seq = build_slerp_noise_latents(
            latent_shape, req.seed_a, req.seed_b, req.n_steps_interp
        )
        gen_req = GenerationRequest(
            request_id=req.request_id,
            category=Category.WILDLIFE_LANDSCAPE,
            model_id=req.model_id,
            profile=req.profile,
            prompt=req.prompt,
            seed=req.seed_a,
            steps=req.steps,
            cfg=req.cfg,
            scheduler=req.scheduler,
            width=req.width,
            height=req.height,
        )

        strip: list[tuple[Image.Image, str]] = []
        imgs_only: list[Image.Image] = []
        with (
            self._manager.lease(req.model_id, req.profile) as engine,
            precision_scope(req.profile),
        ):
            for idx, x_t in enumerate(latents_seq):
                t = idx / (req.n_steps_interp - 1)
                imgs, _ = engine.generate_with_latents(gen_req, x_t)
                img = imgs[0]
                imgs_only.append(img)
                strip.append((img, f"{req.scheduler.value} t={t:.2f}"))

        sims = self._clip.clip_neighbor_smoothness(imgs_only)
        mean_sim = float(np.mean(sims)) if sims else 1.0
        return DiffusionInterpOutcome(
            strip=strip,
            neighbor_similarities=sims,
            mean_smoothness=round(mean_sim, 4),
            scheduler=req.scheduler,
        )

    def diffusion_compare_ddim_vs_euler(
        self, req: DiffusionInterpRequest
    ) -> tuple[DiffusionInterpOutcome, DiffusionInterpOutcome]:
        """Compare deterministic DDIM vs stochastic Euler-a on identical x_T endpoints."""
        ddim_req = req.model_copy(update={"scheduler": SchedulerId.DDIM})
        euler_req = req.model_copy(update={"scheduler": SchedulerId.EULER_A})
        return self.diffusion_interp(ddim_req), self.diffusion_interp(euler_req)

    def diffusion_cfg_sweep(  # noqa: PLR0913
        self,
        prompt: str,
        *,
        seed: int = 42,
        scheduler: SchedulerId = SchedulerId.DPMPP_2M,
        steps: int = 20,
        cfg_values: list[float] | None = None,
        width: int = 512,
        height: int = 512,
    ) -> CfgSweepOutcome:
        """Sweep CFG guidance scale at fixed initial latent x_T."""
        values = cfg_sweep_values(cfg_values)
        x_t = build_slerp_noise_latents((1, 4, height // 8, width // 8), seed, seed, 2)[0]
        strip: list[tuple[Image.Image, str]] = []
        rows: list[dict[str, float]] = []

        with (
            self._manager.lease(ModelId.SD15, ProfileId.P2) as engine,
            precision_scope(ProfileId.P2),
        ):
            for cfg in values:
                req = GenerationRequest(
                    request_id=f"cfg-{uuid.uuid4().hex[:8]}",
                    category=Category.WILDLIFE_LANDSCAPE,
                    model_id=ModelId.SD15,
                    profile=ProfileId.P2,
                    prompt=prompt,
                    seed=seed,
                    steps=steps,
                    cfg=cfg,
                    scheduler=scheduler,
                    width=width,
                    height=height,
                )
                imgs, _ = engine.generate_with_latents(req, x_t)
                img = imgs[0]
                sharp = laplacian_variance(img)
                sat = _saturation_mean(img)
                strip.append((img, f"CFG={cfg:.1f}"))
                rows.append(
                    {
                        "cfg": cfg,
                        "sharpness_lapvar": round(sharp, 2),
                        "mean_saturation": round(sat, 4),
                    }
                )
        return CfgSweepOutcome(strip=strip, table=pd.DataFrame(rows))
