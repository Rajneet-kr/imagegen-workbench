"""Gradio 6 theme and CSS (passed to launch() per Appendix B finding)."""

from __future__ import annotations

import gradio as gr

WORKBENCH_THEME = gr.themes.Soft(
    primary_hue="emerald",
    neutral_hue="slate",
)

WORKBENCH_CSS = """
.vram-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    padding: 10px 14px;
    border-radius: 8px;
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    font-size: 0.9rem;
}
.vram-badge {
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.8rem;
}
.badge-ok { background: #dcfce7; color: #166534; }
.badge-warn { background: #fef3c7; color: #92400e; }
.badge-err { background: #fee2e2; color: #991b1b; }
.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 10px;
    margin-top: 8px;
}
.metric-card {
    padding: 10px 12px;
    border-radius: 8px;
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
}
.metric-label { font-size: 0.78rem; opacity: 0.75; }
.metric-value { font-size: 1.05rem; font-weight: 600; margin-top: 2px; }
.workbench-footer {
    margin-top: 16px;
    font-size: 0.82rem;
    opacity: 0.8;
    text-align: center;
}
"""
