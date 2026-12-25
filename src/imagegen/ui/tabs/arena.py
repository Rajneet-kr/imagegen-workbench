"""Tab 2: Architecture Arena UI and matched-stimulus comparison handler."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import gradio as gr
import pandas as pd
from PIL import Image

from imagegen.contracts import Category, ModelId
from imagegen.services import WorkbenchServices


def _category_stimulus_defaults(
    services: WorkbenchServices, cat_value: str
) -> tuple[str, str, str]:
    cat = Category(cat_value)
    spec = services.categories.get(cat, {})
    prompts = [p["text"] for p in spec.get("prompts", []) if isinstance(p, dict) and "text" in p]
    prompt = prompts[0] if prompts else ""
    classes = spec.get("biggan", {}).get("classes", [])
    cls_name = classes[0] if classes else "tiger"
    note = str(spec.get("biggan", {}).get("note", ""))
    expected = str(spec.get("biggan", {}).get("expected", ""))
    stimulus_md = (
        f"**Matched stimulus:** Diffusion prompt = `{prompt}` | "
        f"BigGAN class = `{cls_name}` (expected: `{expected}`). " + (f"*{note}*" if note else "")
    )
    return prompt, cls_name, stimulus_md


def build_arena_tab(services: WorkbenchServices) -> dict[str, Any]:
    """Build Tab 2 (Architecture Arena) and return handlers/outputs for tests."""
    init_cat = services.settings.ui.default_category.value
    init_prompt, init_cls, init_md = _category_stimulus_defaults(services, init_cat)
    class_choices = services.imagenet_class_choices()

    with gr.Row():
        with gr.Column(scale=4):
            category_dd = gr.Dropdown(
                label="Category",
                choices=[c.value for c in Category],
                value=init_cat,
            )
            prompt_tb = gr.Textbox(label="Matched Diffusion Prompt", value=init_prompt, lines=3)
            imagenet_dd = gr.Dropdown(
                label="Mapped BigGAN ImageNet Class",
                choices=class_choices,
                value=init_cls,
            )
            seed_num = gr.Number(label="Seed", value=42, precision=0)
            models_cbg = gr.CheckboxGroup(
                label="Architectures to Run",
                choices=[
                    ("VAE (Honest 3-panel)", ModelId.VAE_SD15.value),
                    ("BigGAN-deep-256", ModelId.BIGGAN_DEEP_256.value),
                    ("SD 1.5", ModelId.SD15.value),
                    ("SDXL-Turbo", ModelId.SDXL_TURBO.value),
                ],
                value=[
                    ModelId.VAE_SD15.value,
                    ModelId.BIGGAN_DEEP_256.value,
                    ModelId.SD15.value,
                    ModelId.SDXL_TURBO.value,
                ],
            )
            ref_img_in = gr.Image(label="VAE Reference Image (optional)", type="pil")
            use_sd15_ref_chk = gr.Checkbox(label="Use SD 1.5 output as VAE reference", value=True)
            with gr.Accordion("Per-Model Settings", open=False):
                sd15_steps_sl = gr.Slider(
                    label="SD 1.5 Steps", minimum=1, maximum=50, step=1, value=25
                )
                sd15_cfg_sl = gr.Slider(
                    label="SD 1.5 CFG", minimum=0.0, maximum=15.0, step=0.5, value=7.5
                )
                biggan_psi_sl = gr.Slider(
                    label="BigGAN Truncation psi", minimum=0.1, maximum=1.0, step=0.05, value=0.6
                )
                clip_chk = gr.Checkbox(label="Compute CLIP Score", value=True)
            run_btn = gr.Button("Run Architecture Arena", variant="primary")

        with gr.Column(scale=6):
            stimulus_md = gr.Markdown(init_md)
            with gr.Row():
                vae_gal = gr.Gallery(
                    label="VAE (Recon / Prior z~N(0,I) / Noisy)", columns=1, height="auto"
                )
                biggan_gal = gr.Gallery(label="BigGAN-deep-256", columns=1, height="auto")
                sd15_gal = gr.Gallery(label="SD 1.5", columns=1, height="auto")
                sdxl_gal = gr.Gallery(label="SDXL-Turbo", columns=1, height="auto")
            metrics_df = gr.Dataframe(label="Cross-Architecture Comparison")
            tag_defects_btn = gr.Button("Tag defects in Tab 5", size="sm")

    def on_category_change(cat_val: str) -> tuple[str, Any, str]:
        prompt, cls_name, md = _category_stimulus_defaults(services, cat_val)
        return prompt, gr.update(value=cls_name), md

    def on_run_arena(  # noqa: PLR0913, PLR0917
        cat_val: str,
        prompt_val: str,
        imagenet_val: str,
        seed_val: float,
        selected_models: list[str],
        ref_img: Image.Image | None,
        use_sd15_ref: bool,
        sd15_steps: int,
        sd15_cfg: float,
        biggan_psi: float,
        compute_clip: bool,
        progress: gr.Progress | None = None,
    ) -> Iterator[tuple[Any, ...]]:
        empty_df = pd.DataFrame()
        yield [], [], [], [], empty_df, "Running Arena sequentially across selected models..."

        if services.arena is None:
            yield [], [], [], [], empty_df, "ArenaService is not configured."
            return

        def _prog(frac: float, desc: str) -> None:
            if progress is not None:
                progress(frac, desc=desc)

        outcome = services.arena.run(
            category=Category(cat_val),
            prompt=prompt_val,
            imagenet_class=imagenet_val,
            seed=int(seed_val),
            models=[ModelId(m) for m in (selected_models or [])],
            reference_image=ref_img,
            use_sd15_as_vae_ref=bool(use_sd15_ref),
            sd15_steps=int(sd15_steps),
            sd15_cfg=float(sd15_cfg),
            biggan_truncation=float(biggan_psi),
            compute_clip=bool(compute_clip),
            progress_cb=_prog,
        )

        by_model = {
            col.model_id: list(zip(col.images, col.captions, strict=False))
            for col in outcome.columns
        }
        yield (
            by_model.get(ModelId.VAE_SD15, []),
            by_model.get(ModelId.BIGGAN_DEEP_256, []),
            by_model.get(ModelId.SD15, []),
            by_model.get(ModelId.SDXL_TURBO, []),
            outcome.table,
            outcome.matched_stimulus_summary,
        )

    outputs = [vae_gal, biggan_gal, sd15_gal, sdxl_gal, metrics_df, stimulus_md]
    category_dd.change(
        fn=on_category_change,
        inputs=[category_dd],
        outputs=[prompt_tb, imagenet_dd, stimulus_md],
        queue=False,
    )
    run_btn.click(
        fn=on_run_arena,
        inputs=[
            category_dd,
            prompt_tb,
            imagenet_dd,
            seed_num,
            models_cbg,
            ref_img_in,
            use_sd15_ref_chk,
            sd15_steps_sl,
            sd15_cfg_sl,
            biggan_psi_sl,
            clip_chk,
        ],
        outputs=outputs,
    )
    return {
        "on_run_arena": on_run_arena,
        "on_category_change": on_category_change,
        "run_outputs": outputs,
        "tag_defects_btn": tag_defects_btn,
    }
