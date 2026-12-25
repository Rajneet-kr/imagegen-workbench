"""Tab 1: Synthesis Studio UI and handlers."""

from __future__ import annotations

import html
import random
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import gradio as gr

from imagegen.contracts import (
    Category,
    GenerationRequest,
    GenerationResult,
    ModelId,
    ProfileId,
    SchedulerId,
)
from imagegen.services import WorkbenchServices

SEED_MAX = 2_147_483_647


@dataclass(frozen=True)
class ModelControlSpec:
    """Pure visibility/lock rules for Tab 1 controls based on selected ModelId."""

    show_prompt: bool
    show_negative: bool
    show_cfg: bool
    cfg_interactive: bool
    cfg_value: float
    show_steps: bool
    steps_min: int
    steps_max: int
    steps_value: int
    show_scheduler: bool
    scheduler_interactive: bool
    show_resolution: bool
    show_truncation: bool
    show_imagenet_class: bool
    profile_choices: list[str]
    profile_value: str
    turbo_note_visible: bool


def compute_model_control_spec(model_id_str: str) -> ModelControlSpec:
    """Return UI control visibility & lock rules for the selected model."""
    model_id = ModelId(model_id_str)
    if model_id == ModelId.BIGGAN_DEEP_256:
        return ModelControlSpec(
            show_prompt=False,
            show_negative=False,
            show_cfg=False,
            cfg_interactive=False,
            cfg_value=0.0,
            show_steps=False,
            steps_min=1,
            steps_max=100,
            steps_value=1,
            show_scheduler=False,
            scheduler_interactive=False,
            show_resolution=False,
            show_truncation=True,
            show_imagenet_class=True,
            profile_choices=[ProfileId.P0.value, ProfileId.P1.value],
            profile_value=ProfileId.P1.value,
            turbo_note_visible=False,
        )
    if model_id == ModelId.SDXL_TURBO:
        return ModelControlSpec(
            show_prompt=True,
            show_negative=True,
            show_cfg=True,
            cfg_interactive=False,
            cfg_value=0.0,
            show_steps=True,
            steps_min=1,
            steps_max=4,
            steps_value=2,
            show_scheduler=True,
            scheduler_interactive=False,
            show_resolution=True,
            show_truncation=False,
            show_imagenet_class=False,
            profile_choices=[ProfileId.P3.value],
            profile_value=ProfileId.P3.value,
            turbo_note_visible=True,
        )
    return ModelControlSpec(
        show_prompt=True,
        show_negative=True,
        show_cfg=True,
        cfg_interactive=True,
        cfg_value=7.5,
        show_steps=True,
        steps_min=1,
        steps_max=100,
        steps_value=25,
        show_scheduler=True,
        scheduler_interactive=True,
        show_resolution=True,
        show_truncation=False,
        show_imagenet_class=False,
        profile_choices=[p.value for p in ProfileId],
        profile_value=ProfileId.P2.value,
        turbo_note_visible=False,
    )


def render_metric_cards(result: GenerationResult) -> str:
    """Format GenerationResult latency, VRAM, and degradations as HTML metric cards."""
    status_cls = "badge-ok"
    if result.status == "degraded":
        status_cls = "badge-warn"
    elif result.status in {"oom_failed", "error", "unsupported"}:
        status_cls = "badge-err"

    tel = result.telemetry
    cuda_ms = f"{tel.latency_ms:.1f} ms" if tel and tel.latency_ms is not None else "n/a"
    wall_ms = f"{tel.wall_ms:.1f} ms" if tel else "n/a"
    it_s = f"{tel.it_per_s:.2f} it/s" if tel and tel.it_per_s is not None else "n/a"
    alloc_peak = f"{tel.torch_alloc_peak_mib:.1f} MiB" if tel else "n/a"
    nvml_delta = f"{tel.nvml_vram_delta_mib:.1f} MiB" if tel else "n/a"
    degs = ", ".join(result.degradations) if result.degradations else "none"
    err_html = (
        f"<div class='vram-badge badge-err' style='margin-top:8px;'>"
        f"{html.escape(result.error)}</div>"
        if result.error
        else ""
    )

    return (
        f"<div><span class='vram-badge {status_cls}'>"
        f"Status: {html.escape(result.status.upper())}</span> "
        f"<span class='vram-badge badge-warn'>Degradations: {html.escape(degs)}</span></div>"
        "<div class='metric-grid'>"
        f"<div class='metric-card'><div class='metric-label'>CUDA Latency</div>"
        f"<div class='metric-value'>{cuda_ms}</div></div>"
        f"<div class='metric-card'><div class='metric-label'>Wall Time</div>"
        f"<div class='metric-value'>{wall_ms}</div></div>"
        f"<div class='metric-card'><div class='metric-label'>Throughput</div>"
        f"<div class='metric-value'>{it_s}</div></div>"
        f"<div class='metric-card'><div class='metric-label'>Torch Alloc Peak</div>"
        f"<div class='metric-value'>{alloc_peak}</div></div>"
        f"<div class='metric-card'><div class='metric-label'>NVML VRAM Delta</div>"
        f"<div class='metric-value'>{nvml_delta}</div></div>"
        f"<div class='metric-card'><div class='metric-label'>Effective Size / Steps</div>"
        f"<div class='metric-value'>{result.effective_width}x{result.effective_height} "
        f"@ {result.effective_steps}</div></div>"
        "</div>"
        f"{err_html}"
    )


def _category_defaults(
    services: WorkbenchServices, cat_value: str
) -> tuple[list[str], str, str, str | None]:
    cat = Category(cat_value)
    spec = services.categories.get(cat, {})
    prompts = [p["text"] for p in spec.get("prompts", []) if isinstance(p, dict) and "text" in p]
    first_prompt = prompts[0] if prompts else ""
    neg = str(spec.get("negative", ""))
    biggan_classes = spec.get("biggan", {}).get("classes", [])
    first_cls = biggan_classes[0] if biggan_classes else None
    return prompts, first_prompt, neg, first_cls


def _build_controls(services: WorkbenchServices) -> dict[str, Any]:
    init_cat = services.settings.ui.default_category.value
    init_presets, init_prompt, init_neg, init_cls = _category_defaults(services, init_cat)
    class_choices = services.imagenet_class_choices()
    if init_cls is None and class_choices:
        init_cls = class_choices[0]

    category_dd = gr.Dropdown(label="Category", choices=[c.value for c in Category], value=init_cat)
    prompt_preset_dd = gr.Dropdown(label="Prompt Preset", choices=init_presets, value=init_prompt)
    prompt_tb = gr.Textbox(label="Prompt", value=init_prompt, lines=3)
    neg_prompt_tb = gr.Textbox(label="Negative Prompt", value=init_neg, lines=2)
    model_radio = gr.Radio(
        label="Model",
        choices=[
            ("BigGAN-deep-256 (GAN)", ModelId.BIGGAN_DEEP_256.value),
            ("Stable Diffusion 1.5 (Diffusion)", ModelId.SD15.value),
            ("SDXL-Turbo (Distilled Diffusion)", ModelId.SDXL_TURBO.value),
        ],
        value=ModelId.SD15.value,
    )
    turbo_note = gr.Markdown(
        "SDXL-Turbo locks CFG=0.0, steps 1-4, P3 CPU offload, and fp16-fix VAE.",
        visible=False,
    )
    profile_dd = gr.Dropdown(
        label="Optimization Profile",
        choices=[p.value for p in ProfileId],
        value=ProfileId.P2.value,
    )
    with gr.Row():
        seed_num = gr.Number(label="Seed", value=42, precision=0)
        rand_seed_btn = gr.Button("Random", scale=0)
    with gr.Row():
        steps_sl = gr.Slider(label="Steps", minimum=1, maximum=100, step=1, value=25)
        cfg_sl = gr.Slider(label="CFG Scale", minimum=0.0, maximum=20.0, step=0.5, value=7.5)
    with gr.Row():
        scheduler_dd = gr.Dropdown(
            label="Scheduler",
            choices=[s.value for s in SchedulerId],
            value=SchedulerId.DPMPP_2M.value,
        )
        resolution_dd = gr.Dropdown(label="Resolution", choices=[256, 384, 448, 512], value=512)
    truncation_sl = gr.Slider(
        label="Truncation psi (BigGAN)",
        minimum=0.1,
        maximum=1.0,
        step=0.05,
        value=0.6,
        visible=False,
    )
    imagenet_dd = gr.Dropdown(
        label="ImageNet Class (BigGAN)", choices=class_choices, value=init_cls, visible=False
    )
    num_images_sl = gr.Slider(label="Num Images", minimum=1, maximum=4, step=1, value=1)
    generate_btn = gr.Button("Generate", variant="primary")
    return {
        "category_dd": category_dd,
        "prompt_preset_dd": prompt_preset_dd,
        "prompt_tb": prompt_tb,
        "neg_prompt_tb": neg_prompt_tb,
        "model_radio": model_radio,
        "turbo_note": turbo_note,
        "profile_dd": profile_dd,
        "seed_num": seed_num,
        "rand_seed_btn": rand_seed_btn,
        "steps_sl": steps_sl,
        "cfg_sl": cfg_sl,
        "scheduler_dd": scheduler_dd,
        "resolution_dd": resolution_dd,
        "truncation_sl": truncation_sl,
        "imagenet_dd": imagenet_dd,
        "num_images_sl": num_images_sl,
        "generate_btn": generate_btn,
    }


def _make_generate_handler(
    services: WorkbenchServices,
) -> Callable[..., Iterator[tuple[list[str], str, dict[str, Any], str | None, str]]]:
    def on_generate(  # noqa: PLR0913, PLR0917
        category_val: str,
        prompt_val: str,
        neg_val: str,
        model_val: str,
        profile_val: str,
        seed_val: float,
        steps_val: int,
        cfg_val: float,
        scheduler_val: str,
        truncation_val: float,
        imagenet_val: str | None,
        resolution_val: int,
        num_images_val: int,
        progress: gr.Progress | None = None,
    ) -> Iterator[tuple[list[str], str, dict[str, Any], str | None, str]]:
        if progress is not None:
            progress(0.1, desc="Budget check")
        yield [], "<div>Running budget check...</div>", {}, None, "**Stage:** Budget check..."

        run_id = uuid.uuid4().hex[:12]
        req = GenerationRequest(
            request_id=run_id,
            category=Category(category_val),
            model_id=ModelId(model_val),
            profile=ProfileId(profile_val),
            prompt=prompt_val,
            negative_prompt=neg_val or None,
            imagenet_class=imagenet_val,
            truncation=float(truncation_val),
            seed=int(seed_val),
            steps=int(steps_val),
            cfg=float(cfg_val),
            scheduler=SchedulerId(scheduler_val),
            width=int(resolution_val),
            height=int(resolution_val),
            num_images=int(num_images_val),
            offline=services.is_offline(),
        )

        if progress is not None:
            progress(0.35, desc="Loading & generating")
        yield (
            [],
            "<div>Loading model & generating...</div>",
            req.model_dump(mode="json"),
            run_id,
            f"**Stage:** Generating (`{req.model_id.value}` / `{req.profile.value}`)...",
        )

        result = services.synthesis.generate(req)

        if progress is not None:
            progress(1.0, desc="Saved")
        yield (
            result.image_paths,
            render_metric_cards(result),
            result.request.model_dump(mode="json"),
            result.run_id,
            f"**Stage:** Saved run `{result.run_id}` (`{result.status}`).",
        )

    return on_generate


def build_synthesis_tab(services: WorkbenchServices, run_state: gr.State) -> dict[str, Any]:
    """Build Tab 1 (Synthesis Studio) and return handlers/components for testing."""
    with gr.Row():
        with gr.Column(scale=4):
            c = _build_controls(services)
        with gr.Column(scale=6):
            stage_md = gr.Markdown("Ready.")
            gallery = gr.Gallery(label="Generated Images", columns=2, height="auto")
            metrics_html = gr.HTML(value="<div>No run executed yet.</div>")
            with gr.Accordion("Request & Run JSON", open=False):
                request_json = gr.JSON(label="GenerationRequest")
            with gr.Row():
                send_audit_btn = gr.Button("Send to Audit")
                send_arena_btn = gr.Button("Send to Arena")

    def on_category_change(cat_val: str) -> tuple[Any, str, str, Any]:
        presets, prompt, neg, cls_val = _category_defaults(services, cat_val)
        return (
            gr.update(choices=presets, value=prompt),
            prompt,
            neg,
            gr.update(value=cls_val) if cls_val else gr.update(),
        )

    def on_model_change(model_val: str) -> tuple[Any, ...]:
        spec = compute_model_control_spec(model_val)
        return (
            gr.update(visible=spec.show_prompt),
            gr.update(visible=spec.show_prompt),
            gr.update(visible=spec.show_negative),
            gr.update(
                visible=spec.show_cfg, interactive=spec.cfg_interactive, value=spec.cfg_value
            ),
            gr.update(
                visible=spec.show_steps,
                minimum=spec.steps_min,
                maximum=spec.steps_max,
                value=spec.steps_value,
            ),
            gr.update(visible=spec.show_scheduler, interactive=spec.scheduler_interactive),
            gr.update(visible=spec.show_resolution),
            gr.update(visible=spec.show_truncation),
            gr.update(visible=spec.show_imagenet_class),
            gr.update(choices=spec.profile_choices, value=spec.profile_value),
            gr.update(visible=spec.turbo_note_visible),
        )

    on_generate = _make_generate_handler(services)
    model_change_outputs = [
        c["prompt_preset_dd"],
        c["prompt_tb"],
        c["neg_prompt_tb"],
        c["cfg_sl"],
        c["steps_sl"],
        c["scheduler_dd"],
        c["resolution_dd"],
        c["truncation_sl"],
        c["imagenet_dd"],
        c["profile_dd"],
        c["turbo_note"],
    ]
    generate_inputs = [
        c["category_dd"],
        c["prompt_tb"],
        c["neg_prompt_tb"],
        c["model_radio"],
        c["profile_dd"],
        c["seed_num"],
        c["steps_sl"],
        c["cfg_sl"],
        c["scheduler_dd"],
        c["truncation_sl"],
        c["imagenet_dd"],
        c["resolution_dd"],
        c["num_images_sl"],
    ]
    generate_outputs = [gallery, metrics_html, request_json, run_state, stage_md]

    c["category_dd"].change(
        fn=on_category_change,
        inputs=[c["category_dd"]],
        outputs=[c["prompt_preset_dd"], c["prompt_tb"], c["neg_prompt_tb"], c["imagenet_dd"]],
        queue=False,
    )
    c["prompt_preset_dd"].change(
        fn=lambda val: val or "",
        inputs=[c["prompt_preset_dd"]],
        outputs=[c["prompt_tb"]],
        queue=False,
    )
    c["model_radio"].change(
        fn=on_model_change,
        inputs=[c["model_radio"]],
        outputs=model_change_outputs,
        queue=False,
    )
    c["rand_seed_btn"].click(
        fn=lambda: random.randint(0, SEED_MAX),  # noqa: S311
        outputs=[c["seed_num"]],
        queue=False,
    )
    c["generate_btn"].click(fn=on_generate, inputs=generate_inputs, outputs=generate_outputs)

    return {
        "on_generate": on_generate,
        "on_model_change": on_model_change,
        "on_category_change": on_category_change,
        "generate_outputs": generate_outputs,
        "model_change_outputs": model_change_outputs,
        "send_audit_btn": send_audit_btn,
        "send_arena_btn": send_arena_btn,
    }
