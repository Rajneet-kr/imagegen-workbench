"""Tab 6: History, Diff & Report Export."""

from __future__ import annotations

import json
from typing import Any

import gradio as gr
import pandas as pd

from imagegen.contracts import Category, GenerationResult, ModelId, ProfileId
from imagegen.services import WorkbenchServices

RUN_TABLE_COLUMNS = [
    "run_id",
    "created_at",
    "status",
    "model_id",
    "category",
    "profile",
    "seed",
    "steps",
    "cfg",
    "prompt",
]


def _runs_to_df(runs: list[GenerationResult]) -> pd.DataFrame:
    if not runs:
        return pd.DataFrame(columns=RUN_TABLE_COLUMNS)
    rows = [
        {
            "run_id": r.run_id,
            "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "status": r.status,
            "model_id": r.request.model_id.value,
            "category": r.request.category.value,
            "profile": r.request.profile.value,
            "seed": r.request.seed,
            "steps": r.request.steps,
            "cfg": r.request.cfg,
            "prompt": r.request.prompt[:60],
        }
        for r in runs
    ]
    return pd.DataFrame(rows)


def build_history_tab(services: WorkbenchServices) -> dict[str, Any]:  # noqa: PLR0915
    """Construct Tab 6 (History, Diff & Report Export) and return handler handles."""
    defect_codes = services.audit.all_defect_codes() if services.audit else []

    with gr.Row():
        f_category = gr.Dropdown(
            label="Category",
            choices=["all", *[c.value for c in Category]],
            value="all",
        )
        f_model = gr.Dropdown(
            label="Model",
            choices=["all", *[m.value for m in ModelId]],
            value="all",
        )
        f_profile = gr.Dropdown(
            label="Profile",
            choices=["all", *[p.value for p in ProfileId]],
            value="all",
        )
        f_status = gr.Dropdown(
            label="Status",
            choices=[
                "all",
                "ok",
                "oom_recovered",
                "oom_failed",
                "unsupported",
                "cancelled",
                "error",
            ],
            value="all",
        )
        f_defect = gr.Dropdown(
            label="Defect Code",
            choices=["all", *defect_codes],
            value="all",
        )
        f_seed = gr.Textbox(label="Seed", value="", placeholder="e.g. 42")
        filter_btn = gr.Button("Refresh / Filter Runs", variant="secondary")

    runs_df = gr.Dataframe(value=_runs_to_df([]), label="Recorded Runs")

    with gr.Row():
        with gr.Column(scale=5):
            gr.Markdown("### Run Detail & Reproducibility")
            inspect_dd = gr.Dropdown(
                label="Select Run ID",
                choices=[],
                allow_custom_value=True,
            )
            with gr.Row():
                inspect_btn = gr.Button("Inspect Run Detail")
                reproduce_btn = gr.Button("Reproduce Selected Run", variant="secondary")
            repro_md = gr.Markdown("")
            detail_json = gr.Code(label="Run Request, Telemetry & Audit Tags", language="json")

        with gr.Column(scale=5):
            gr.Markdown("### Side-by-Side Diff Viewer")
            with gr.Row():
                diff_a_dd = gr.Dropdown(label="Run A", choices=[], allow_custom_value=True)
                diff_b_dd = gr.Dropdown(label="Run B", choices=[], allow_custom_value=True)
                diff_btn = gr.Button("Compare Runs (Diff)")
            diff_slider = gr.ImageSlider(label="Run A vs Run B Image Slider", type="filepath")
            diff_ssim_md = gr.Markdown("Select Run A and Run B to compare.")
            diff_metrics_df = gr.Dataframe(label="Metric Deltas (Run B - Run A)")
            diff_params_df = gr.Dataframe(label="Changed Parameters")

    gr.Markdown("### One-Click Report Bundle Export")
    with gr.Row():
        export_bundle_btn = gr.Button("Export Report Bundle (.zip)", variant="primary")
        bundle_dl = gr.DownloadButton(label="Download Report Bundle (.zip)", visible=False)
    bundle_md = gr.Markdown("")

    def on_filter_runs(  # noqa: PLR0913, PLR0917
        cat_val: str,
        model_val: str,
        prof_val: str,
        status_val: str,
        defect_val: str,
        seed_val: str,
    ) -> tuple[pd.DataFrame, Any, Any, Any]:
        if services.history is None:
            empty = _runs_to_df([])
            upd = gr.update(choices=[])
            return empty, upd, upd, upd

        parsed_seed: int | None = None
        if seed_val and seed_val.strip().lstrip("-").isdigit():
            parsed_seed = int(seed_val.strip())

        runs = services.history.query_filtered(
            category=Category(cat_val) if cat_val and cat_val != "all" else None,
            model_id=ModelId(model_val) if model_val and model_val != "all" else None,
            profile=ProfileId(prof_val) if prof_val and prof_val != "all" else None,
            status=status_val if status_val and status_val != "all" else None,
            defect_code=defect_val if defect_val and defect_val != "all" else None,
            seed=parsed_seed,
        )
        choices = [r.run_id for r in runs]
        first_id = choices[0] if choices else None
        second_id = choices[1] if len(choices) > 1 else first_id
        return (
            _runs_to_df(runs),
            gr.update(choices=choices, value=first_id),
            gr.update(choices=choices, value=first_id),
            gr.update(choices=choices, value=second_id),
        )

    def on_inspect_run(run_id: str | None) -> str:
        if not run_id or services.history is None:
            return "{}"
        detail = services.history.get_run_detail(run_id)
        if detail is None:
            return json.dumps({"error": f"Run {run_id} not found"}, indent=2)
        run_obj = detail["run"]
        telemetry_list = detail["telemetry"]
        payload = {
            "run": run_obj.model_dump(mode="json"),  # type: ignore[union-attr]
            "telemetry": [t.model_dump(mode="json") for t in telemetry_list],  # type: ignore[attr-defined]
            "audits": detail["audits"],
        }
        return json.dumps(payload, indent=2)

    def on_diff_runs(
        run_id_a: str | None,
        run_id_b: str | None,
    ) -> tuple[Any, str, pd.DataFrame, pd.DataFrame]:
        empty_metrics = pd.DataFrame(columns=["metric", "run_a", "run_b", "delta"])
        empty_params = pd.DataFrame(columns=["parameter", "run_a", "run_b"])
        if not run_id_a or not run_id_b or services.history is None:
            return None, "Select both Run A and Run B.", empty_metrics, empty_params
        try:
            diff = services.history.diff_runs(run_id_a, run_id_b)
        except KeyError as exc:
            return None, str(exc), empty_metrics, empty_params

        slider_val = (
            (diff.image_a_path, diff.image_b_path)
            if diff.image_a_path and diff.image_b_path
            else None
        )
        ssim_str = f"{diff.ssim:.6f}" if diff.ssim is not None else "n/a"
        summary = (
            f"Comparing `{diff.run_id_a}` vs `{diff.run_id_b}` | "
            f"SSIM: **{ssim_str}** | Changed params: **{len(diff.changed_params)}**"
        )
        metrics_df = pd.DataFrame(diff.metric_deltas) if diff.metric_deltas else empty_metrics
        params_df = pd.DataFrame(diff.changed_params) if diff.changed_params else empty_params
        return slider_val, summary, metrics_df, params_df

    def on_reproduce(run_id: str | None) -> str:
        if not run_id or services.history is None:
            return "Select a valid Run ID to reproduce."
        try:
            res = services.history.reproduce_run(run_id)
        except KeyError as exc:
            return str(exc)
        return res.summary

    def on_export_bundle() -> tuple[str, Any]:
        if services.report is None:
            return "ReportService is not configured.", gr.update(visible=False)
        manifest = services.report.export_bundle()
        msg = (
            f"Exported report bundle `{manifest.bundle_id}` ({len(manifest.files)} files, "
            f"{manifest.run_count} runs, {manifest.audit_count} audits) to `{manifest.output_dir}`."
        )
        dl_update = (
            gr.update(value=str(manifest.zip_path), visible=True)
            if manifest.zip_path is not None
            else gr.update(visible=False)
        )
        return msg, dl_update

    filter_inputs = [f_category, f_model, f_profile, f_status, f_defect, f_seed]
    filter_outputs: list[Any] = [runs_df, inspect_dd, diff_a_dd, diff_b_dd]
    diff_outputs: list[Any] = [diff_slider, diff_ssim_md, diff_metrics_df, diff_params_df]
    export_outputs: list[Any] = [bundle_md, bundle_dl]

    filter_btn.click(
        fn=on_filter_runs,
        inputs=filter_inputs,
        outputs=filter_outputs,
        queue=False,
    )
    inspect_btn.click(
        fn=on_inspect_run,
        inputs=[inspect_dd],
        outputs=[detail_json],
        queue=False,
    )
    diff_btn.click(
        fn=on_diff_runs,
        inputs=[diff_a_dd, diff_b_dd],
        outputs=diff_outputs,
        queue=False,
    )
    reproduce_btn.click(
        fn=on_reproduce,
        inputs=[inspect_dd],
        outputs=[repro_md],
    )
    export_bundle_btn.click(
        fn=on_export_bundle,
        outputs=export_outputs,
        queue=False,
    )

    return {
        "on_filter_runs": on_filter_runs,
        "on_inspect_run": on_inspect_run,
        "on_diff_runs": on_diff_runs,
        "on_reproduce": on_reproduce,
        "on_export_bundle": on_export_bundle,
        "filter_outputs": filter_outputs,
        "diff_outputs": diff_outputs,
        "export_outputs": export_outputs,
    }
