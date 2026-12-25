"""Global VRAM header bar refreshed by gr.Timer(2.0)."""

from __future__ import annotations

import html
from typing import Any

import gradio as gr

from imagegen.contracts import ManagerState, ManagerStatus
from imagegen.services import WorkbenchServices


def render_vram_html(status: ManagerStatus, *, offline: bool) -> str:
    """Format ManagerStatus into a compact HTML VRAM status bar."""
    state_cls = "badge-ok"
    if status.state in {ManagerState.BUSY, ManagerState.LOADING, ManagerState.EVICTING}:
        state_cls = "badge-warn"
    elif status.state == ManagerState.ERROR:
        state_cls = "badge-err"

    model_str = status.model_id.value if status.model_id else "none"
    prof_str = status.profile.value if status.profile else "-"
    nvml_str = (
        f"{status.nvml_used_mib:.0f} / {status.nvml_total_mib:.0f} MiB"
        if status.nvml_used_mib is not None and status.nvml_total_mib is not None
        else "n/a"
    )
    util_str = f"{status.gpu_util_pct:.0f}%" if status.gpu_util_pct is not None else "n/a"
    temp_str = f"{status.temp_c:.0f} °C" if status.temp_c is not None else "n/a"
    offline_str = "ON" if offline else "OFF"
    err_html = (
        f"<span class='vram-badge badge-err'>{html.escape(status.error)}</span>"
        if status.error
        else ""
    )

    return (
        "<div class='vram-bar'>"
        f"<span class='vram-badge {state_cls}'>{html.escape(status.state.value.upper())}</span>"
        f"<span><strong>Model:</strong> {html.escape(model_str)} ({html.escape(prof_str)})</span>"
        f"<span><strong>Torch Alloc/Res:</strong> "
        f"{status.torch_alloc_mib:.1f} / {status.torch_reserved_mib:.1f} MiB</span>"
        f"<span><strong>NVML Used/Total:</strong> {nvml_str}</span>"
        f"<span><strong>Util:</strong> {util_str}</span>"
        f"<span><strong>Temp:</strong> {temp_str}</span>"
        f"<span><strong>Offline:</strong> {offline_str}</span>"
        f"{err_html}"
        "</div>"
    )


def build_vram_header(services: WorkbenchServices, *, refresh_s: float = 2.0) -> dict[str, Any]:
    """Build the global VRAM bar, timer, offline toggle, and Unload GPU button."""
    with gr.Row(equal_height=True):
        with gr.Column(scale=7):
            vram_html = gr.HTML(
                value=render_vram_html(services.vram_status(), offline=services.is_offline())
            )
        with gr.Column(scale=2):
            offline_chk = gr.Checkbox(
                label="Offline mode (HF_HUB_OFFLINE)",
                value=services.is_offline(),
            )
        with gr.Column(scale=1):
            unload_btn = gr.Button("Unload GPU", variant="secondary")

    timer = gr.Timer(value=refresh_s)

    def _refresh() -> str:
        return render_vram_html(services.vram_status(), offline=services.is_offline())

    def _toggle_offline(flag: bool) -> str:
        services.set_offline(bool(flag))
        return render_vram_html(services.vram_status(), offline=services.is_offline())

    def _unload() -> str:
        st = services.unload_gpu()
        return render_vram_html(st, offline=services.is_offline())

    timer.tick(fn=_refresh, outputs=[vram_html], queue=False)
    offline_chk.change(fn=_toggle_offline, inputs=[offline_chk], outputs=[vram_html], queue=False)
    unload_btn.click(fn=_unload, outputs=[vram_html], queue=False)

    return {
        "vram_html": vram_html,
        "offline_chk": offline_chk,
        "unload_btn": unload_btn,
        "timer": timer,
    }
