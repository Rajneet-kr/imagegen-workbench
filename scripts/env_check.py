"""Environment fingerprint & CUDA/NVML WDDM sanity check for imagegen-workbench."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pynvml
import torch

MIB = 1024 * 1024
DEFAULT_OUTPUT = Path("docs/results/env.json")


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _decode_nvml_str(val: str | bytes) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def collect_env() -> dict[str, Any]:
    """Collect Python, PyTorch, CUDA, library, and NVML device-level WDDM telemetry."""
    _load_dotenv()
    cuda_available = torch.cuda.is_available()
    torch_gpu: dict[str, Any] = {}
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        torch_gpu = {
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0),
            "total_memory_mib": round(props.total_memory / MIB, 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
        }

    nvml_info: dict[str, Any] = {}
    pynvml.nvmlInit()
    try:
        driver_version = _decode_nvml_str(pynvml.nvmlSystemGetDriverVersion())
        device_count = pynvml.nvmlDeviceGetCount()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        gpu_name = _decode_nvml_str(pynvml.nvmlDeviceGetName(handle))
        try:
            temp_c = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        except pynvml.NVMLError:
            temp_c = None
        nvml_info = {
            "driver_version": driver_version,
            "device_count": device_count,
            "gpu_name": gpu_name,
            "memory_total_mib": round(mem.total / MIB, 2),
            "memory_used_mib": round(mem.used / MIB, 2),
            "memory_free_mib": round(mem.free / MIB, 2),
            "temperature_c": temp_c,
            "wddm_device_level_ok": True,
        }
    finally:
        pynvml.nvmlShutdown()

    return {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "hf_home": os.environ.get("HF_HOME"),
        "torch": {
            "version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if cuda_available else None,
            "gpu": torch_gpu,
        },
        "nvml": nvml_info,
        "packages": {
            "torchvision": _pkg_version("torchvision"),
            "diffusers": _pkg_version("diffusers"),
            "transformers": _pkg_version("transformers"),
            "accelerate": _pkg_version("accelerate"),
            "safetensors": _pkg_version("safetensors"),
            "huggingface_hub": _pkg_version("huggingface_hub"),
            "gradio": _pkg_version("gradio"),
            "pydantic": _pkg_version("pydantic"),
            "nvidia_ml_py": _pkg_version("nvidia-ml-py"),
            "pytorch_pretrained_biggan": _pkg_version("pytorch-pretrained-biggan"),
            "scikit_image": _pkg_version("scikit-image"),
            "opencv_python_headless": _pkg_version("opencv-python-headless"),
            "ruff": _pkg_version("ruff"),
            "pytest": _pkg_version("pytest"),
        },
    }


def main() -> int:
    """Run environment check, print summary, and write docs/results/env.json."""
    info = collect_env()
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    t = info["torch"]
    n = info["nvml"]
    p = info["packages"]
    print(f"Python:        {info['python_version']} ({info['python_executable']})")
    print(f"PyTorch:       {t['version']} (CUDA={t['cuda_version']}, cuDNN={t['cudnn_version']})")
    print(f"CUDA OK:       {t['cuda_available']}")
    if t["cuda_available"]:
        g = t["gpu"]
        print(
            f"GPU (torch):   {g['device_name']} "
            f"({g['total_memory_mib']:.1f} MiB, SM {g['compute_capability']})"
        )
    print(
        f"NVML (WDDM):   {n['gpu_name']} | driver {n['driver_version']} | "
        f"used={n['memory_used_mib']:.1f} MiB, free={n['memory_free_mib']:.1f} MiB, "
        f"total={n['memory_total_mib']:.1f} MiB, temp={n['temperature_c']} C"
    )
    print(
        f"Key libs:      diffusers={p['diffusers']}, transformers={p['transformers']}, "
        f"gradio={p['gradio']}, accelerate={p['accelerate']}"
    )
    print(f"Wrote fingerprint: {DEFAULT_OUTPUT}")

    if not t["cuda_available"]:
        print("ERROR: CUDA is not available.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
