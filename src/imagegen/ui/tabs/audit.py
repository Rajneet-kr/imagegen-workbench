"""Tab 5: Defect & Limitation Audit."""

from __future__ import annotations

from typing import Any, Literal, cast

import gradio as gr
import pandas as pd
from PIL import Image

from imagegen.contracts import Category, ModelId
from imagegen.services import WorkbenchServices
from imagegen.ui.components.defect_form import (
    build_defect_form,
    collect_checked_codes,
    split_codes_for_groups,
)


def _defect_plot_df(services: WorkbenchServices) -> pd.DataFrame:
    if services.audit is None:
        return pd.DataFrame({"category": [], "defect_code": [], "count": []})
    rows = services.audit.defect_counts_by_category(confirmed_only=True)
    if not rows:
        return pd.DataFrame({"category": [], "defect_code": [], "count": []})
    return pd.DataFrame(rows)


def _limitations_preview(services: WorkbenchServices) -> str:
    if services.audit is None:
        return "AuditService is not configured."
    return services.audit.generate_limitations_paragraph()


def _run_picker_choices(
    services: WorkbenchServices,
) -> tuple[list[tuple[str, str]], dict[str, dict[str, str]]]:
    if services.audit is None:
        return [], {}
    items = services.audit.list_auditable_runs(limit=100)
    choices = [(item["label"], item["run_id"]) for item in items]
    lookup = {item["run_id"]: item for item in items}
    return choices, lookup


def build_audit_tab(services: WorkbenchServices) -> dict[str, Any]:  # noqa: PLR0915
    """Construct Tab 5 (Defect & Limitation Audit) and return handler handles."""
    taxonomy_cats = services.audit.taxonomy_categories() if services.audit else {}
    init_choices, _ = _run_picker_choices(services)

    with gr.Row():
        with gr.Column(scale=4):
            gr.Markdown("### 1. Select Run or Upload Image")
            with gr.Row():
                run_picker_dd = gr.Dropdown(
                    label="Recorded Run",
                    choices=init_choices,
                    value=init_choices[0][1] if init_choices else None,
                    allow_custom_value=True,
                )
                refresh_runs_btn = gr.Button("Refresh Runs", size="sm")
            upload_img = gr.Image(label="Image to Audit (auto-filled or uploaded)", type="pil")
            with gr.Row():
                cat_dd = gr.Dropdown(
                    label="Category",
                    choices=[c.value for c in Category],
                    value=Category.PORTRAIT.value,
                )
                model_dd = gr.Dropdown(
                    label="Model",
                    choices=[m.value for m in ModelId],
                    value=ModelId.SD15.value,
                )
            prompt_tb = gr.Textbox(label="Prompt / Context", lines=2)
            run_proxies_btn = gr.Button("Run Proxy Metrics", variant="secondary")

            gr.Markdown("### 2. Structured Defect Tagging (Manual Confirmation Required)")
            form = build_defect_form(taxonomy_cats)

        with gr.Column(scale=6):
            annotated_img = gr.Image(
                label="Annotated Image (border reflects pass / warn / fail)",
                type="pil",
            )
            suggested_md = gr.Markdown(
                "Click **Run Proxy Metrics** to evaluate sharpness, entropy, Hough lines, "
                "saturation, OCR, and CLIP proxies."
            )
            proxy_df = gr.Dataframe(label="Proxy Metrics & Threshold Flags")
            audit_status_md = gr.Markdown("")
            defect_plot = gr.BarPlot(
                value=_defect_plot_df(services),
                x="category",
                y="count",
                color="defect_code",
                title="Confirmed Defect Counts by Category",
            )
            limitations_tb = gr.Textbox(
                label="Auto-Generated Limitations Paragraph (Template-Based)",
                value=_limitations_preview(services),
                lines=4,
                interactive=False,
            )

    proxy_state = gr.State(value={})

    def on_refresh_runs() -> Any:
        choices, _ = _run_picker_choices(services)
        return gr.update(choices=choices)

    def on_select_run(run_id: str | None) -> tuple[Any, str, str, str, str]:
        if not run_id or services.audit is None:
            return None, Category.PORTRAIT.value, ModelId.SD15.value, "", ""
        _, lookup = _run_picker_choices(services)
        meta = lookup.get(run_id)
        if meta is None:
            return (
                None,
                Category.PORTRAIT.value,
                ModelId.SD15.value,
                "",
                f"Run `{run_id}` not found in SQLite.",
            )
        img_path = meta.get("image_path") or None
        return (
            img_path,
            meta.get("category", Category.PORTRAIT.value),
            meta.get("model_id", ModelId.SD15.value),
            meta.get("prompt", ""),
            f"Loaded run `{run_id}` metadata for audit.",
        )

    def on_run_proxies(
        run_id: str | None,
        uploaded_img: Image.Image | None,
        cat_val: str,
        model_val: str,
        prompt_val: str,
    ) -> tuple[Any, ...]:
        empty_df = pd.DataFrame(columns=["metric", "value", "flag"])
        empty_groups = [[] for _ in form.group_boxes]
        if services.audit is None:
            return (None, empty_df, "AuditService is not configured.", {}, *empty_groups)

        try:
            res = services.audit.run_proxy_metrics(
                run_id=run_id or None,
                image=uploaded_img,
                category=Category(cat_val),
                model_id=ModelId(model_val),
                prompt=prompt_val or "",
            )
        except (ValueError, FileNotFoundError) as exc:
            return (None, empty_df, f"Cannot evaluate proxies: {exc}", {}, *empty_groups)

        rows = [
            {
                "metric": name,
                "value": round(val, 4),
                "flag": res.proxy_flags.get(name, "info"),
            }
            for name, val in res.proxies.items()
        ]
        df = pd.DataFrame(rows)
        if res.suggested_codes:
            sugg_str = ", ".join(f"`{c}`" for c in res.suggested_codes)
            msg = (
                f"**Suggested defect codes (advisory - confirm manually before saving):** "
                f"{sugg_str}"
            )
        else:
            msg = "All evaluated proxy checks passed or had no threshold failures."

        state_payload = {
            "image_path": res.image_path,
            "proxies": res.proxies,
            "proxy_flags": res.proxy_flags,
            "suggested_codes": res.suggested_codes,
        }
        grouped = split_codes_for_groups(res.suggested_codes, form)
        return (res.annotated_image, df, msg, state_payload, *grouped)

    def on_save_audit(  # noqa: PLR0913, PLR0917
        run_id: str | None,
        uploaded_img: Image.Image | None,
        cat_val: str,
        model_val: str,
        severity_val: int,
        notes_val: str,
        state_payload: dict[str, Any] | None,
        *group_values: list[str],
    ) -> tuple[str, pd.DataFrame, str]:
        if services.audit is None:
            return "AuditService is not configured.", _defect_plot_df(services), ""

        payload = state_payload or {}
        img_path = str(payload.get("image_path") or "")
        if not img_path and uploaded_img is not None:
            img_path = "uploaded_image"

        confirmed_codes = collect_checked_codes(group_values)
        sev = int(severity_val or 0)
        sev_lit = cast(Literal[0, 1, 2, 3], max(0, min(3, sev)))
        rec = services.audit.save_audit(
            run_id=run_id or None,
            image_path=img_path,
            category=Category(cat_val),
            model_id=ModelId(model_val),
            defect_codes=confirmed_codes,
            severity=sev_lit,
            notes=notes_val or "",
            suggested_codes=list(payload.get("suggested_codes") or []),
            proxies=dict(payload.get("proxies") or {}),
            proxy_flags=dict(payload.get("proxy_flags") or {}),
        )
        tags_text = ", ".join(rec.defect_codes) if rec.defect_codes else "none"
        status_msg = (
            f"Saved audit `{rec.audit_id}` (severity={rec.severity}, confirmed=[{tags_text}])."
        )
        return status_msg, _defect_plot_df(services), _limitations_preview(services)

    def load_run_into_audit(run_id: str | None) -> tuple[Any, ...]:
        choices, _ = _run_picker_choices(services)
        img_path, cat, model, prompt, msg = on_select_run(run_id)
        return (
            gr.update(choices=choices, value=run_id),
            img_path,
            cat,
            model,
            prompt,
            msg,
        )

    proxy_outputs: list[Any] = [
        annotated_img,
        proxy_df,
        suggested_md,
        proxy_state,
        *form.group_boxes,
    ]
    save_inputs: list[Any] = [
        run_picker_dd,
        upload_img,
        cat_dd,
        model_dd,
        form.severity_radio,
        form.notes_tb,
        proxy_state,
        *form.group_boxes,
    ]
    save_outputs: list[Any] = [audit_status_md, defect_plot, limitations_tb]
    select_outputs: list[Any] = [upload_img, cat_dd, model_dd, prompt_tb, audit_status_md]

    refresh_runs_btn.click(fn=on_refresh_runs, outputs=[run_picker_dd], queue=False)
    run_picker_dd.change(
        fn=on_select_run,
        inputs=[run_picker_dd],
        outputs=select_outputs,
        queue=False,
    )
    run_proxies_btn.click(
        fn=on_run_proxies,
        inputs=[run_picker_dd, upload_img, cat_dd, model_dd, prompt_tb],
        outputs=proxy_outputs,
    )
    form.save_btn.click(
        fn=on_save_audit,
        inputs=save_inputs,
        outputs=save_outputs,
        queue=False,
    )

    return {
        "on_refresh_runs": on_refresh_runs,
        "on_select_run": on_select_run,
        "on_run_proxies": on_run_proxies,
        "on_save_audit": on_save_audit,
        "load_run_into_audit": load_run_into_audit,
        "run_picker_dd": run_picker_dd,
        "select_outputs": select_outputs,
        "proxy_outputs": proxy_outputs,
        "save_outputs": save_outputs,
    }
