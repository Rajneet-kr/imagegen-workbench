"""Gradio 6 API verification smoke script (SDD Appendix B checklist)."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd


def _sig_params(obj: Any) -> set[str]:
    try:
        return set(inspect.signature(obj).parameters.keys())
    except (TypeError, ValueError):
        return set()


def _dummy_generate(progress: gr.Progress | None = None) -> Iterator[str]:
    if progress is not None:
        progress(0.0, desc="Starting")
        progress(1.0, desc="Done")
    yield "ok"


def _tick_fn() -> str:
    return "tick"


def main() -> int:
    """Verify Gradio 6 signatures and component instantiation without launching a server."""
    print(f"Gradio version: {gr.__version__}")
    findings: list[tuple[str, str, str]] = []

    blocks_params = _sig_params(gr.Blocks.__init__)
    launch_params = _sig_params(gr.Blocks.launch)
    theme_loc = [
        loc
        for loc, params in [("Blocks()", blocks_params), ("launch()", launch_params)]
        if "theme" in params
    ]
    css_loc = [
        loc
        for loc, params in [("Blocks()", blocks_params), ("launch()", launch_params)]
        if "css" in params
    ]
    findings.append(
        (
            "theme/css placement",
            "DIFF" if theme_loc != ["Blocks()"] or css_loc != ["Blocks()"] else "PASS",
            f"theme in {theme_loc}, css in {css_loc}",
        )
    )

    gallery_params = _sig_params(gr.Gallery.__init__)
    df_params = _sig_params(gr.Dataframe.__init__)
    lineplot_params = _sig_params(gr.LinePlot.__init__)
    barplot_params = _sig_params(gr.BarPlot.__init__)
    dl_params = _sig_params(gr.DownloadButton.__init__)
    queue_params = _sig_params(gr.Blocks.queue)

    has_image_slider = hasattr(gr, "ImageSlider")
    findings.append(
        (
            "gr.ImageSlider",
            "PASS" if has_image_slider else "DIFF",
            "available" if has_image_slider else "missing; use 2-image fallback",
        )
    )

    blocks_kwargs: dict[str, Any] = {}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Soft()
    if "css" in blocks_params:
        blocks_kwargs["css"] = ".vram-bar { font-size: 0.9rem; }"

    with gr.Blocks(**blocks_kwargs) as demo:
        status = gr.HTML("idle")
        timer = gr.Timer(2.0)
        timer.tick(_tick_fn, outputs=[status])

        _gallery = gr.Gallery(label="Outputs", columns=2, height="auto")
        df_sample = pd.DataFrame({"model": ["sd15"], "latency_ms": [123.4]})
        _df = gr.Dataframe(value=df_sample.style.highlight_min(subset=["latency_ms"]))
        if has_image_slider:
            _slider = gr.ImageSlider(label="Diff")

        plot_df = pd.DataFrame({"x": [0.0, 0.5], "y": [30.0, 25.0]})
        _lp = gr.LinePlot(value=plot_df, x="x", y="y", title="PSNR vs sigma")
        _bp = gr.BarPlot(value=plot_df, x="x", y="y", title="Defects")

        btn = gr.Button("Run")
        btn.click(_dummy_generate, outputs=[status])
        _dl = gr.DownloadButton(label="Download Bundle", value=Path("pyproject.toml"))

    demo.queue(default_concurrency_limit=1)

    findings.extend(
        [
            ("gr.Timer + .tick", "PASS", f"Timer params={sorted(_sig_params(gr.Timer.__init__))}"),
            (
                "gr.Gallery",
                "PASS",
                f"columns={'columns' in gallery_params}, "
                f"object_fit={'object_fit' in gallery_params}",
            ),
            (
                "gr.Dataframe + Styler",
                "PASS",
                f"headers={'headers' in df_params}, datatype={'datatype' in df_params}",
            ),
            (
                "gr.LinePlot / gr.BarPlot",
                "PASS",
                f"LinePlot(x,y)={ {'x', 'y'} <= lineplot_params }, "
                f"BarPlot(x,y)={ {'x', 'y'} <= barplot_params }",
            ),
            (
                "gr.DownloadButton",
                "PASS",
                f"value={'value' in dl_params}, accepts Path",
            ),
            (
                "gr.Progress in generator",
                "PASS",
                "bound generator click event without error",
            ),
            (
                "queue(default_concurrency_limit=1)",
                "PASS" if "default_concurrency_limit" in queue_params else "DIFF",
                "default_concurrency_limit in queue() = "
                f"{'default_concurrency_limit' in queue_params}",
            ),
        ]
    )

    print("\n--- Appendix B Gradio API Report ---")
    for name, verdict, detail in findings:
        print(f"[{verdict:4s}] {name}: {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
