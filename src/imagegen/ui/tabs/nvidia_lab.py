"""Tab 4: NVIDIA Optimization Lab UI."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import gradio as gr
import pandas as pd

from imagegen.contracts import Category, ModelId, ProfileId
from imagegen.services import WorkbenchServices

_SUPPORT_HINTS: dict[str, str] = {
    ModelId.SD15.value: "Supports P0, P1b, P1, P2, and P3. P2 is recommended on 8 GB.",
    ModelId.BIGGAN_DEEP_256.value: (
        "Supports P0 (FP32) and P1 (FP16) only; P2/P3 are marked n/a (no SDPA/VAE)."
    ),
    ModelId.SDXL_TURBO.value: (
        "Supports P3 (model CPU offload) only; P0/P1b/P1/P2 are marked unsupported_expected_oom."
    ),
}


def _build_lab_controls(services: WorkbenchServices) -> dict[str, Any]:
    init_cat = Category.ARCHITECTURE.value
    cat_spec = services.categories.get(Category.ARCHITECTURE, {})
    prompts = cat_spec.get("prompts", [])
    init_prompt = (
        prompts[0]["text"]
        if prompts and isinstance(prompts[0], dict)
        else "wide-angle photo of a symmetrical modern atrium"
    )
    default_profiles = [
        ProfileId.P0.value,
        ProfileId.P1B.value,
        ProfileId.P1.value,
        ProfileId.P2.value,
    ]
    model_dd = gr.Dropdown(
        label="Model",
        choices=[ModelId.SD15.value, ModelId.BIGGAN_DEEP_256.value, ModelId.SDXL_TURBO.value],
        value=ModelId.SD15.value,
    )
    support_md = gr.Markdown(_SUPPORT_HINTS[ModelId.SD15.value])
    profiles_cbg = gr.CheckboxGroup(
        label="Profiles",
        choices=[p.value for p in ProfileId],
        value=default_profiles,
    )
    category_dd = gr.Dropdown(
        label="Category Preset", choices=[c.value for c in Category], value=init_cat
    )
    prompt_tb = gr.Textbox(label="Prompt", value=init_prompt, lines=2)
    with gr.Row():
        steps_sl = gr.Slider(label="Steps", minimum=1, maximum=50, step=1, value=25)
        res_dd = gr.Dropdown(label="Resolution", choices=[256, 384, 448, 512, 640], value=512)
    with gr.Row():
        batch_sl = gr.Slider(label="Batch Size", minimum=1, maximum=4, step=1, value=1)
        seed_num = gr.Number(label="Seed", value=42, precision=0)
    mem_stress_chk = gr.Checkbox(
        label="Memory stress (batch 2 @ 640x640, shows VAE slicing benefit)", value=False
    )
    with gr.Row():
        warmup_num = gr.Number(label="Warmup", value=2, precision=0)
        repeats_num = gr.Number(label="Repeats", value=5, precision=0)
        cooldown_num = gr.Number(label="Cooldown (s)", value=20, precision=0)
    run_btn = gr.Button("Run Optimization Matrix", variant="primary")
    return {
        "model_dd": model_dd,
        "support_md": support_md,
        "profiles_cbg": profiles_cbg,
        "category_dd": category_dd,
        "prompt_tb": prompt_tb,
        "steps_sl": steps_sl,
        "res_dd": res_dd,
        "batch_sl": batch_sl,
        "seed_num": seed_num,
        "mem_stress_chk": mem_stress_chk,
        "warmup_num": warmup_num,
        "repeats_num": repeats_num,
        "cooldown_num": cooldown_num,
        "run_btn": run_btn,
    }


def build_nvidia_lab_tab(services: WorkbenchServices) -> dict[str, Any]:
    """Build Tab 4 (NVIDIA Optimization Lab) and return handler/output handles."""
    with gr.Row():
        with gr.Column(scale=4):
            c = _build_lab_controls(services)
        with gr.Column(scale=6):
            status_md = gr.Markdown("Select model and profiles, then run optimization matrix.")
            results_df = gr.Dataframe(label="Profile Benchmark Results")
            with gr.Row():
                lat_plot = gr.Plot(label="Latency (ms, IQR)")
                vram_plot = gr.Plot(label="Peak VRAM vs 8 GB / 7 GB Ceiling")
                spd_plot = gr.Plot(label="Speedup vs P0")
            gr.Markdown("### Image Parity Across Profiles (Same Seed + SSIM vs P0)")
            parity_gal = gr.Gallery(label="Image Parity", columns=4, height="auto")
            parity_df = gr.Dataframe(label="SSIM Parity Table")
            with gr.Row():
                dl_csv = gr.DownloadButton(label="Download CSV")
                dl_chart = gr.DownloadButton(label="Download PNG Chart")
                dl_md = gr.DownloadButton(label="Download Markdown Snippet")
            md_preview = gr.Markdown("")

    def on_model_change(model_val: str) -> tuple[str, Any, int]:
        hint = _SUPPORT_HINTS.get(model_val, "")
        if model_val == ModelId.BIGGAN_DEEP_256.value:
            return hint, gr.update(value=[ProfileId.P0.value, ProfileId.P1.value]), 1
        if model_val == ModelId.SDXL_TURBO.value:
            return hint, gr.update(value=[ProfileId.P0.value, ProfileId.P3.value]), 2
        sd15_profs = [
            ProfileId.P0.value,
            ProfileId.P1B.value,
            ProfileId.P1.value,
            ProfileId.P2.value,
        ]
        return hint, gr.update(value=sd15_profs), 25

    def on_stress_toggle(stressed: bool) -> tuple[int, int]:
        return (2, 640) if stressed else (1, 512)

    def on_category_change(cat_val: str) -> str:
        spec = services.categories.get(Category(cat_val), {})
        ps = spec.get("prompts", [])
        if ps and isinstance(ps[0], dict):
            return str(ps[0].get("text", ""))
        return ""

    def on_run_lab(  # noqa: PLR0913, PLR0917
        model_val: str,
        profile_vals: list[str],
        cat_val: str,
        prompt_val: str,
        steps_val: int,
        res_val: int,
        batch_val: int,
        warmup_val: float,
        repeats_val: float,
        cooldown_val: float,
        seed_val: float,
        progress: gr.Progress | None = None,
    ) -> Iterator[tuple[Any, ...]]:
        empty_df = pd.DataFrame()
        yield (
            "Running optimization matrix...",
            empty_df,
            None,
            None,
            None,
            [],
            empty_df,
            None,
            None,
            None,
            "",
        )
        if services.optimization is None:
            yield (
                "OptimizationService unavailable.",
                empty_df,
                None,
                None,
                None,
                [],
                empty_df,
                None,
                None,
                None,
                "",
            )
            return

        def _prog(frac: float, desc: str) -> None:
            if progress is not None:
                progress(frac, desc=desc)

        out = services.optimization.run_matrix(
            model_id=ModelId(model_val),
            profiles=[ProfileId(p) for p in (profile_vals or [])],
            category=Category(cat_val),
            prompt=prompt_val,
            steps=int(steps_val),
            resolution=int(res_val),
            batch_size=int(batch_val),
            warmup=int(warmup_val),
            repeats=int(repeats_val),
            cooldown_s=int(cooldown_val),
            seed=int(seed_val),
            progress_cb=_prog,
        )
        yield (
            f"Completed optimization matrix for `{model_val}`.",
            out.table,
            out.latency_fig,
            out.vram_fig,
            out.speedup_fig,
            out.parity_gallery,
            out.parity_df,
            out.csv_path,
            out.chart_path,
            out.markdown_path,
            out.markdown_snippet,
        )

    outputs = [
        status_md,
        results_df,
        lat_plot,
        vram_plot,
        spd_plot,
        parity_gal,
        parity_df,
        dl_csv,
        dl_chart,
        dl_md,
        md_preview,
    ]
    c["model_dd"].change(
        fn=on_model_change,
        inputs=[c["model_dd"]],
        outputs=[c["support_md"], c["profiles_cbg"], c["steps_sl"]],
        queue=False,
    )
    c["mem_stress_chk"].change(
        fn=on_stress_toggle,
        inputs=[c["mem_stress_chk"]],
        outputs=[c["batch_sl"], c["res_dd"]],
        queue=False,
    )
    c["category_dd"].change(
        fn=on_category_change, inputs=[c["category_dd"]], outputs=[c["prompt_tb"]], queue=False
    )
    c["run_btn"].click(
        fn=on_run_lab,
        inputs=[
            c["model_dd"],
            c["profiles_cbg"],
            c["category_dd"],
            c["prompt_tb"],
            c["steps_sl"],
            c["res_dd"],
            c["batch_sl"],
            c["warmup_num"],
            c["repeats_num"],
            c["cooldown_num"],
            c["seed_num"],
        ],
        outputs=outputs,
    )
    return {
        "on_run_lab": on_run_lab,
        "on_model_change": on_model_change,
        "on_stress_toggle": on_stress_toggle,
        "run_outputs": outputs,
    }
