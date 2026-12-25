"""Enforce architectural module import and CUDA-placement boundaries from SDD Section 2.1."""

from __future__ import annotations

import ast
from pathlib import Path

BANNED_CUDA_PATTERNS = (
    '.to("cuda")',
    ".to('cuda')",
    '.to("cpu")',
    ".to('cpu')",
    "enable_model_cpu_offload",
    "enable_sequential_cpu_offload",
    "empty_cache(",
)


def _imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_contracts_imports_no_sibling_packages() -> None:
    forbidden_prefixes = (
        "imagegen.manager",
        "imagegen.engines",
        "imagegen.optimization",
        "imagegen.latent",
        "imagegen.telemetry",
        "imagegen.metrics",
        "imagegen.services",
        "imagegen.storage",
        "imagegen.exporters",
        "imagegen.ui",
        "imagegen.settings",
        "imagegen.logging_setup",
    )
    for py_file in Path("src/imagegen/contracts").glob("*.py"):
        imports = _imported_modules(py_file)
        for mod in imports:
            assert not mod.startswith(forbidden_prefixes), f"{py_file} imports {mod}"


def test_telemetry_latent_metrics_never_import_manager_or_engines() -> None:
    for pkg in ("telemetry", "latent", "metrics"):
        for py_file in Path(f"src/imagegen/{pkg}").glob("*.py"):
            imports = _imported_modules(py_file)
            for mod in imports:
                assert not mod.startswith(("imagegen.manager", "imagegen.engines")), (
                    f"{py_file} imports {mod}"
                )


def test_ui_imports_services_contracts_and_settings_only() -> None:
    forbidden_prefixes = (
        "imagegen.manager",
        "imagegen.engines",
        "imagegen.optimization",
        "imagegen.latent",
        "imagegen.telemetry",
        "imagegen.metrics",
        "imagegen.storage",
        "imagegen.exporters",
    )
    for py_file in Path("src/imagegen/ui").rglob("*.py"):
        imports = _imported_modules(py_file)
        for mod in imports:
            assert not mod.startswith(forbidden_prefixes), f"{py_file} imports {mod}"


def test_cuda_and_offload_calls_restricted_to_manager_and_optimization() -> None:
    allowed_dirs = {
        Path("src/imagegen/manager"),
        Path("src/imagegen/optimization"),
    }
    for py_file in Path("src/imagegen").rglob("*.py"):
        if any(py_file.is_relative_to(d) for d in allowed_dirs):
            continue
        text = py_file.read_text(encoding="utf-8")
        for pat in BANNED_CUDA_PATTERNS:
            assert pat not in text, f"{py_file} contains forbidden CUDA/offload call {pat!r}"
