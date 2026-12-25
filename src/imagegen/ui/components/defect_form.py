"""Reusable structured defect-audit form component across taxonomy categories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gradio as gr

TAXONOMY_GROUPS = (
    "anatomy",
    "geometry",
    "typography",
    "attribute_binding",
    "mode_collapse_artifacts",
)


@dataclass
class DefectFormHandles:
    """Gradio components composing the structured manual defect form."""

    group_keys: list[str]
    group_boxes: list[gr.CheckboxGroup]
    severity_radio: gr.Radio
    notes_tb: gr.Textbox
    save_btn: gr.Button
    code_to_group: dict[str, int]


def build_defect_form(taxonomy_categories: dict[str, dict[str, Any]]) -> DefectFormHandles:
    """Construct grouped CheckboxGroups per defect taxonomy category plus severity and notes."""
    group_keys: list[str] = []
    group_boxes: list[gr.CheckboxGroup] = []
    code_to_group: dict[str, int] = {}

    ordered_keys = [k for k in TAXONOMY_GROUPS if k in taxonomy_categories]
    for extra in taxonomy_categories:
        if extra not in ordered_keys:
            ordered_keys.append(extra)

    for idx, key in enumerate(ordered_keys):
        spec = taxonomy_categories.get(key, {})
        label = str(spec.get("label", key.replace("_", " ").title()))
        raw_codes = spec.get("codes", {}) if isinstance(spec, dict) else {}
        choices: list[tuple[str, str]] = []
        for code, desc in raw_codes.items():
            code_str = str(code)
            choices.append((f"{code_str} - {desc}", code_str))
            code_to_group[code_str] = idx
        box = gr.CheckboxGroup(label=label, choices=choices, value=[])
        group_keys.append(key)
        group_boxes.append(box)

    severity_radio = gr.Radio(
        label="Severity",
        choices=[("0 - None", 0), ("1 - Minor", 1), ("2 - Moderate", 2), ("3 - Severe", 3)],
        value=0,
    )
    notes_tb = gr.Textbox(
        label="Auditor Notes",
        lines=3,
        placeholder="Record concrete failure observations or model limitations...",
    )
    save_btn = gr.Button("Save Audit", variant="primary")
    return DefectFormHandles(
        group_keys=group_keys,
        group_boxes=group_boxes,
        severity_radio=severity_radio,
        notes_tb=notes_tb,
        save_btn=save_btn,
        code_to_group=code_to_group,
    )


def split_codes_for_groups(
    codes: list[str],
    handles: DefectFormHandles,
) -> list[list[str]]:
    """Distribute defect codes across CheckboxGroups matching TAXONOMY_GROUPS order."""
    buckets: list[list[str]] = [[] for _ in handles.group_boxes]
    for code in codes:
        idx = handles.code_to_group.get(code)
        if idx is not None and code not in buckets[idx]:
            buckets[idx].append(code)
    return buckets


def collect_checked_codes(group_values: tuple[list[str], ...] | list[list[str]]) -> list[str]:
    """Flatten and deduplicate confirmed defect codes across all taxonomy CheckboxGroups."""
    merged: list[str] = []
    for grp in group_values:
        for code in grp or []:
            if code not in merged:
                merged.append(str(code))
    return merged
