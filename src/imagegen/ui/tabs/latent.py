"""Tab 3: Latent Space Explorer (3a Autoencoder, 3b GAN, 3c Diffusion)."""

from __future__ import annotations

from typing import Any

import gradio as gr
import pandas as pd
from PIL import Image

from imagegen.contracts import DiffusionInterpRequest, ModelId, ProfileId, SchedulerId
from imagegen.services import WorkbenchServices


def _build_vae_subtab(services: WorkbenchServices) -> dict[str, Any]:
    with gr.Row():
        with gr.Column(scale=4):
            vae_img_a = gr.Image(label="Input Image (blank = sample pattern)", type="pil")
            vae_model_dd = gr.Dropdown(
                label="VAE Model",
                choices=[ModelId.VAE_SD15.value, ModelId.VAE_SDXL_FIX.value],
                value=ModelId.VAE_SD15.value,
            )
            use_mean_chk = gr.Checkbox(label="Use latent mean (unchecked = sample())", value=True)
            sigma_sl = gr.Slider(
                label="Noise sigma (x latent std)", minimum=0.0, maximum=2.0, step=0.05, value=0.0
            )
            seed_num = gr.Number(label="Seed", value=42, precision=0)
            roundtrip_btn = gr.Button("Run VAE Roundtrip & Noise Sweep", variant="primary")
            gr.Markdown("### Latent SLERP")
            vae_img_b = gr.Image(label="Partner Image B (optional)", type="pil")
            slerp_t_sl = gr.Slider(label="SLERP t", minimum=0.0, maximum=1.0, step=0.05, value=0.5)
            slerp_steps_sl = gr.Slider(label="Strip Steps", minimum=2, maximum=10, step=1, value=5)
            slerp_btn = gr.Button("Run VAE SLERP Strip")

        with gr.Column(scale=6):
            facts_md = gr.Markdown("Run roundtrip to inspect latent compression & distribution.")
            with gr.Row():
                orig_out = gr.Image(label="Original")
                recon_out = gr.Image(label="Reconstruction")
                diff_out = gr.Image(label="Difference Heatmap")
            with gr.Row():
                channels_out = gr.Image(label="4 Latent Channels")
                hist_plot = gr.Plot(label="Latent Histogram vs N(0, 1)")
            sweep_plot = gr.Plot(label="PSNR & SSIM vs Noise Sigma")
            sweep_gal = gr.Gallery(label="Noise Sweep Strip", columns=4, height="auto")
            sweep_df = gr.Dataframe(label="Noise Sweep Metrics")
            slerp_mid_out = gr.Image(label="SLERP Point t")
            slerp_gal = gr.Gallery(label="SLERP Strip", columns=5, height="auto")
            slerp_df = gr.Dataframe(label="SLERP Endpoint PSNR")

    def on_vae_roundtrip(
        img_a: Image.Image | None,
        model_val: str,
        use_mean: bool,
        sigma: float,
        seed_val: float,
    ) -> tuple[Any, ...]:
        if services.latent is None:
            return (
                None,
                None,
                None,
                None,
                None,
                "LatentService unavailable.",
                None,
                [],
                pd.DataFrame(),
            )
        rt = services.latent.vae_roundtrip(
            img_a,
            model_id=ModelId(model_val),
            use_mean=bool(use_mean),
            noise_sigma=float(sigma),
            seed=int(seed_val),
        )
        sw = services.latent.vae_noise_sweep(
            rt.original,
            model_id=ModelId(model_val),
            use_mean=bool(use_mean),
            seed=int(seed_val),
        )
        f = rt.facts
        card = (
            f"**Latent Facts:** pixel `{f.pixel_shape}` (`{f.pixel_values:,}` values) -> "
            f"latent `{f.latent_shape}` (`{f.latent_values:,}` values) = "
            f"**{f.ratio_label}** compression | "
            f"PSNR = `{rt.psnr_db:.2f} dB`, SSIM = `{rt.ssim:.4f}` | "
            f"mean=`{f.mean}`, std=`{f.std}`, NaN retry=`{rt.nan_triggered}`"
        )
        return (
            rt.original,
            rt.reconstruction,
            rt.diff_heatmap,
            rt.channel_grid,
            rt.histogram_fig,
            card,
            sw.curve_fig,
            sw.strip,
            sw.table,
        )

    def on_vae_slerp(  # noqa: PLR0913, PLR0917
        img_a: Image.Image | None,
        img_b: Image.Image | None,
        model_val: str,
        slerp_t: float,
        n_steps: int,
        seed_val: float,
    ) -> tuple[Any, list[tuple[Image.Image, str]], pd.DataFrame]:
        if services.latent is None:
            return None, [], pd.DataFrame()
        out = services.latent.vae_slerp(
            img_a,
            img_b,
            model_id=ModelId(model_val),
            slerp_t=float(slerp_t),
            n_steps=int(n_steps),
            seed=int(seed_val),
        )
        return out.interpolated, out.strip, out.table

    rt_outputs = [
        orig_out,
        recon_out,
        diff_out,
        channels_out,
        hist_plot,
        facts_md,
        sweep_plot,
        sweep_gal,
        sweep_df,
    ]
    slerp_outputs = [slerp_mid_out, slerp_gal, slerp_df]
    roundtrip_btn.click(
        fn=on_vae_roundtrip,
        inputs=[vae_img_a, vae_model_dd, use_mean_chk, sigma_sl, seed_num],
        outputs=rt_outputs,
    )
    slerp_btn.click(
        fn=on_vae_slerp,
        inputs=[vae_img_a, vae_img_b, vae_model_dd, slerp_t_sl, slerp_steps_sl, seed_num],
        outputs=slerp_outputs,
    )
    return {
        "on_vae_roundtrip": on_vae_roundtrip,
        "rt_outputs": rt_outputs,
        "on_vae_slerp": on_vae_slerp,
        "slerp_outputs": slerp_outputs,
    }


def _build_gan_subtab(services: WorkbenchServices) -> dict[str, Any]:
    class_choices = services.imagenet_class_choices()
    default_cls = class_choices[0] if class_choices else "tiger"
    second_cls = class_choices[1] if len(class_choices) > 1 else default_cls

    with gr.Row():
        with gr.Column(scale=4):
            cls_a_dd = gr.Dropdown(
                label="ImageNet Class A", choices=class_choices, value=default_cls
            )
            cls_b_dd = gr.Dropdown(label="Partner Class B", choices=class_choices, value=second_cls)
            seed_a_num = gr.Number(label="Seed A", value=42, precision=0)
            seed_b_num = gr.Number(label="Partner Seed B", value=1234, precision=0)
            psi_min_sl = gr.Slider(label="psi min", minimum=0.1, maximum=1.0, step=0.05, value=0.2)
            psi_max_sl = gr.Slider(label="psi max", minimum=0.1, maximum=1.0, step=0.05, value=1.0)
            psi_steps_sl = gr.Slider(label="psi points", minimum=2, maximum=10, step=1, value=6)
            n_interp_sl = gr.Slider(
                label="Interpolation Steps", minimum=2, maximum=12, step=1, value=6
            )
            gan_btn = gr.Button("Run BigGAN Truncation & Interpolations", variant="primary")

        with gr.Column(scale=6):
            psi_gal = gr.Gallery(label="Truncation Sweep Strip (same z)", columns=6, height="auto")
            psi_plot = gr.Plot(label="Diversity vs Fidelity Curve")
            psi_df = gr.Dataframe(label="Truncation Sweep Metrics")
            seed_gal = gr.Gallery(label="Seed SLERP Strip", columns=6, height="auto")
            cls_gal = gr.Gallery(label="Class Linear Interpolation Strip", columns=6, height="auto")

    def on_gan_explore(  # noqa: PLR0913, PLR0917
        cls_a: str,
        cls_b: str,
        seed_a: float,
        seed_b: float,
        psi_min: float,
        psi_max: float,
        psi_steps: int,
        n_interp: int,
    ) -> tuple[Any, ...]:
        if services.latent is None:
            return [], None, pd.DataFrame(), [], []
        sw = services.latent.gan_truncation_sweep(
            cls_a,
            seed=int(seed_a),
            psi_min=float(psi_min),
            psi_max=float(psi_max),
            psi_steps=int(psi_steps),
        )
        psi_mid = float((psi_min + psi_max) / 2.0)
        seed_strip = services.latent.gan_seed_interp(
            cls_a,
            seed_a=int(seed_a),
            seed_b=int(seed_b),
            truncation=psi_mid,
            n_interp=int(n_interp),
        )
        cls_strip = services.latent.gan_class_interp(
            cls_a,
            cls_b,
            seed=int(seed_a),
            truncation=psi_mid,
            n_interp=int(n_interp),
        )
        return sw.strip, sw.curve_fig, sw.table, seed_strip, cls_strip

    gan_outputs = [psi_gal, psi_plot, psi_df, seed_gal, cls_gal]
    gan_btn.click(
        fn=on_gan_explore,
        inputs=[
            cls_a_dd,
            cls_b_dd,
            seed_a_num,
            seed_b_num,
            psi_min_sl,
            psi_max_sl,
            psi_steps_sl,
            n_interp_sl,
        ],
        outputs=gan_outputs,
    )
    return {"on_gan_explore": on_gan_explore, "gan_outputs": gan_outputs}


def _build_diffusion_subtab(services: WorkbenchServices) -> dict[str, Any]:
    with gr.Row():
        with gr.Column(scale=4):
            prompt_tb = gr.Textbox(
                label="Prompt",
                value="misty mountain valley with a lake at sunrise, wide angle landscape photo",
                lines=2,
            )
            seed_a_num = gr.Number(label="Seed A", value=42, precision=0)
            seed_b_num = gr.Number(label="Seed B", value=1234, precision=0)
            n_interp_sl = gr.Slider(
                label="Interpolation Steps", minimum=2, maximum=12, step=1, value=6
            )
            scheduler_dd = gr.Dropdown(
                label="Scheduler (DDIM deterministic default)",
                choices=[SchedulerId.DDIM.value, SchedulerId.EULER_A.value],
                value=SchedulerId.DDIM.value,
            )
            sched_warn = gr.Markdown(
                "Euler-a is stochastic and re-injects noise per step, "
                "breaking smooth latent SLERP.",
                visible=False,
            )
            steps_sl = gr.Slider(label="Denoising Steps", minimum=5, maximum=50, step=1, value=20)
            cfg_sl = gr.Slider(label="CFG Scale", minimum=1.0, maximum=15.0, step=0.5, value=7.5)
            compare_chk = gr.Checkbox(label="Compare DDIM vs Euler-a side-by-side", value=False)
            interp_btn = gr.Button("Run Diffusion SLERP", variant="primary")
            cfg_sweep_btn = gr.Button("Run CFG Sweep Strip")

        with gr.Column(scale=6):
            smooth_md = gr.Markdown("Run interpolation to measure neighbor CLIP cosine smoothness.")
            primary_gal = gr.Gallery(label="Interpolation Strip", columns=6, height="auto")
            compare_gal = gr.Gallery(
                label="Euler-a Comparison Strip", columns=6, height="auto", visible=False
            )
            cfg_gal = gr.Gallery(label="CFG Sweep Strip", columns=6, height="auto")
            cfg_df = gr.Dataframe(label="CFG Sweep Metrics")

    def on_scheduler_change(sched_val: str) -> Any:
        return gr.update(visible=(sched_val == SchedulerId.EULER_A.value))

    def on_diff_interp(  # noqa: PLR0913, PLR0917
        prompt_val: str,
        seed_a: float,
        seed_b: float,
        n_interp: int,
        sched_val: str,
        steps_val: int,
        cfg_val: float,
        compare_both: bool,
    ) -> tuple[Any, ...]:
        if services.latent is None:
            return [], gr.update(value=[], visible=False), "LatentService unavailable."
        req = DiffusionInterpRequest(
            request_id="diff-interp",
            model_id=ModelId.SD15,
            profile=ProfileId.P2,
            prompt=prompt_val,
            seed_a=int(seed_a),
            seed_b=int(seed_b),
            n_steps_interp=int(n_interp),
            scheduler=SchedulerId(sched_val),
            steps=int(steps_val),
            cfg=float(cfg_val),
        )
        if compare_both:
            ddim_out, euler_out = services.latent.diffusion_compare_ddim_vs_euler(req)
            md = (
                f"**DDIM** mean neighbor CLIP cosine = `{ddim_out.mean_smoothness:.4f}` | "
                f"**Euler-a** mean neighbor CLIP cosine = `{euler_out.mean_smoothness:.4f}`"
            )
            return ddim_out.strip, gr.update(value=euler_out.strip, visible=True), md

        out = services.latent.diffusion_interp(req)
        md = (
            f"**{out.scheduler.value}** mean neighbor CLIP cosine = `{out.mean_smoothness:.4f}` "
            f"| per-step = `{[round(x, 4) for x in out.neighbor_similarities]}`"
        )
        return out.strip, gr.update(value=[], visible=False), md

    def on_cfg_sweep(
        prompt_val: str, seed_a: float, sched_val: str, steps_val: int
    ) -> tuple[list[tuple[Image.Image, str]], pd.DataFrame]:
        if services.latent is None:
            return [], pd.DataFrame()
        out = services.latent.diffusion_cfg_sweep(
            prompt_val,
            seed=int(seed_a),
            scheduler=SchedulerId(sched_val),
            steps=int(steps_val),
        )
        return out.strip, out.table

    interp_outputs = [primary_gal, compare_gal, smooth_md]
    cfg_outputs = [cfg_gal, cfg_df]

    scheduler_dd.change(
        fn=on_scheduler_change, inputs=[scheduler_dd], outputs=[sched_warn], queue=False
    )
    interp_btn.click(
        fn=on_diff_interp,
        inputs=[
            prompt_tb,
            seed_a_num,
            seed_b_num,
            n_interp_sl,
            scheduler_dd,
            steps_sl,
            cfg_sl,
            compare_chk,
        ],
        outputs=interp_outputs,
    )
    cfg_sweep_btn.click(
        fn=on_cfg_sweep,
        inputs=[prompt_tb, seed_a_num, scheduler_dd, steps_sl],
        outputs=cfg_outputs,
    )
    return {
        "on_diff_interp": on_diff_interp,
        "interp_outputs": interp_outputs,
        "on_cfg_sweep": on_cfg_sweep,
        "cfg_outputs": cfg_outputs,
    }


def build_latent_tab(services: WorkbenchServices) -> dict[str, Any]:
    """Build Tab 3 (Latent Space Explorer) with 3 sub-tabs (Autoencoder, GAN, Diffusion)."""
    with gr.Tabs():
        with gr.Tab("3a. Autoencoder (VAE)"):
            vae_handles = _build_vae_subtab(services)
        with gr.Tab("3b. GAN (BigGAN)"):
            gan_handles = _build_gan_subtab(services)
        with gr.Tab("3c. Diffusion (SD 1.5)"):
            diff_handles = _build_diffusion_subtab(services)
    return {
        "vae": vae_handles,
        "gan": gan_handles,
        "diffusion": diff_handles,
    }
