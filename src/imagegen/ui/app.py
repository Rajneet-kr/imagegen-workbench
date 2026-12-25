"""Gradio 6 workbench shell assembling global VRAM header and tabs."""

from __future__ import annotations

from typing import Any

import gradio as gr

from imagegen.services import WorkbenchServices
from imagegen.ui.components.vram_header import build_vram_header
from imagegen.ui.tabs.arena import build_arena_tab
from imagegen.ui.tabs.audit import build_audit_tab
from imagegen.ui.tabs.history import build_history_tab
from imagegen.ui.tabs.latent import build_latent_tab
from imagegen.ui.tabs.nvidia_lab import build_nvidia_lab_tab
from imagegen.ui.tabs.synthesis import build_synthesis_tab


def build_app(services: WorkbenchServices) -> gr.Blocks:
    """Construct the Gradio 6 workbench Blocks without theme/css (pass those to launch())."""
    with gr.Blocks(title="ImageGen Workbench") as demo:
        gr.Markdown("# ImageGen Workbench — Generative AI Synthesis & Defect Analysis")
        run_state = gr.State(value=None)

        build_vram_header(services, refresh_s=services.settings.ui.vram_refresh_s)

        with gr.Tabs() as main_tabs:
            with gr.Tab("1. Synthesis Studio", id="tab_1"):
                tab1_handles = build_synthesis_tab(services, run_state)
            with gr.Tab("2. Architecture Arena", id="tab_2"):
                tab2_handles = build_arena_tab(services)
            with gr.Tab("3. Latent Space Explorer", id="tab_3"):
                tab3_handles = build_latent_tab(services)
            with gr.Tab("4. NVIDIA Optimization Lab", id="tab_4"):
                tab4_handles = build_nvidia_lab_tab(services)
            with gr.Tab("5. Defect & Limitation Audit", id="tab_5"):
                tab5_handles = build_audit_tab(services)
            with gr.Tab("6. History, Diff & Export", id="tab_6"):
                tab6_handles = build_history_tab(services)

        def _send_to_audit(rid: str | None) -> tuple[Any, ...]:
            loaded = tab5_handles["load_run_into_audit"](rid)
            return (gr.Tabs(selected="tab_5"), *loaded)

        def _arena_tag_defects() -> tuple[Any, ...]:
            latest_id: str | None = None
            if services.audit is not None:
                recent = services.audit.list_auditable_runs(limit=1)
                if recent:
                    latest_id = recent[0]["run_id"]
            loaded = tab5_handles["load_run_into_audit"](latest_id)
            return (gr.Tabs(selected="tab_5"), *loaded)

        audit_transfer_outputs: list[Any] = [
            main_tabs,
            tab5_handles["run_picker_dd"],
            *tab5_handles["select_outputs"],
        ]
        tab1_handles["send_audit_btn"].click(
            fn=_send_to_audit,
            inputs=[run_state],
            outputs=audit_transfer_outputs,
            queue=False,
        )
        tab1_handles["send_arena_btn"].click(
            fn=lambda: gr.Tabs(selected="tab_2"),
            outputs=[main_tabs],
            queue=False,
        )
        tab2_handles["tag_defects_btn"].click(
            fn=_arena_tag_defects,
            outputs=audit_transfer_outputs,
            queue=False,
        )

        gr.Markdown(
            "Research & educational use only. Safety checker is disabled on SD 1.5 for "
            "unfiltered defect analysis and VRAM parity.",
            elem_classes=["workbench-footer"],
        )

    demo.queue(default_concurrency_limit=1)
    demo._imagegen_tab1 = tab1_handles  # type: ignore[attr-defined]
    demo._imagegen_tab2 = tab2_handles  # type: ignore[attr-defined]
    demo._imagegen_tab3 = tab3_handles  # type: ignore[attr-defined]
    demo._imagegen_tab4 = tab4_handles  # type: ignore[attr-defined]
    demo._imagegen_tab5 = tab5_handles  # type: ignore[attr-defined]
    demo._imagegen_tab6 = tab6_handles  # type: ignore[attr-defined]
    return demo
