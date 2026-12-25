"""Prefetch Hugging Face weights into HF_HOME and run Milestone 0 model spikes."""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download

DEFAULT_HF_HOME = r"E:\hf_cache"
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def _ensure_hf_env() -> Path:
    """Ensure HF_HOME is set (reading .env if present) and return the cache path."""
    env_file = Path(".env")
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())
    hf_home = Path(os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME))
    hf_home.mkdir(parents=True, exist_ok=True)
    return hf_home


@dataclass(frozen=True)
class ModelSpec:
    """Hugging Face repository and selective allow_patterns for prefetching."""

    key: str
    repo_id: str
    allow_patterns: tuple[str, ...]
    notes: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "sd15": ModelSpec(
        key="sd15",
        repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        allow_patterns=(
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "text_encoder/model.fp16.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ),
        notes="Includes fp32 (for P0 baseline) and fp16 safetensors; skips safety_checker",
    ),
    "sdxl_turbo": ModelSpec(
        key="sdxl_turbo",
        repo_id="stabilityai/sdxl-turbo",
        allow_patterns=(
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "text_encoder_2/config.json",
            "text_encoder_2/model.fp16.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
        ),
        notes="FP16 variants only; VAE replaced by vae_sdxl_fix",
    ),
    "vae_sdxl_fix": ModelSpec(
        key="vae_sdxl_fix",
        repo_id="madebyollin/sdxl-vae-fp16-fix",
        allow_patterns=("config.json", "diffusion_pytorch_model.safetensors"),
        notes="FP16-safe SDXL VAE (avoids NaN in FP16)",
    ),
    "clip": ModelSpec(
        key="clip",
        repo_id="openai/clip-vit-base-patch32",
        allow_patterns=(
            "config.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.json",
            "special_tokens_map.json",
            "pytorch_model.bin",
            "model.safetensors",
        ),
        notes="Aux CLIP ViT-B/32 for quality & diversity metrics",
    ),
}


def _matches_any(filename: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(filename, pat) for pat in patterns)


def cmd_list(selected: list[str]) -> int:
    """List repositories, matched files, and sizes without downloading."""
    api = HfApi()
    grand_total = 0
    for key in selected:
        spec = MODEL_SPECS[key]
        info = api.model_info(spec.repo_id, files_metadata=True)
        matched = [
            s for s in (info.siblings or []) if _matches_any(s.rfilename, spec.allow_patterns)
        ]
        total_bytes = sum(s.size or 0 for s in matched)
        grand_total += total_bytes
        print(f"\n[{spec.key}] {spec.repo_id} ({spec.notes})")
        for s in matched:
            size_mib = (s.size or 0) / MIB
            print(f"  - {s.rfilename:55s} {size_mib:8.2f} MiB")
        print(f"  Total matched: {len(matched)} files, {total_bytes / GIB:.2f} GiB")

    print(f"\nGrand total across selected repos: {grand_total / GIB:.2f} GiB")
    return 0


def cmd_download(selected: list[str], hf_home: Path) -> int:
    """Download matched patterns into HF_HOME via snapshot_download."""
    hub_cache = hf_home / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)
    for key in selected:
        spec = MODEL_SPECS[key]
        print(f"\nDownloading [{spec.key}] {spec.repo_id} ...")
        local_path = snapshot_download(
            repo_id=spec.repo_id,
            allow_patterns=list(spec.allow_patterns),
            cache_dir=hub_cache,
        )
        print(f"  Cached at: {local_path}")
    return 0


def spike_sd15() -> int:
    """Spike (b): verify SD 1.5 community repo IDs resolve cleanly on Hugging Face Hub."""
    api = HfApi()
    candidates = [
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "sd-legacy/stable-diffusion-v1-5",
    ]
    print("\n--- Spike (b): SD 1.5 Repo ID Resolution ---")
    any_ok = False
    for repo_id in candidates:
        try:
            info = api.model_info(repo_id, files_metadata=True)
            siblings = [s.rfilename for s in (info.siblings or [])]
            has_fp16 = "unet/diffusion_pytorch_model.fp16.safetensors" in siblings
            has_fp32 = "unet/diffusion_pytorch_model.safetensors" in siblings
            print(
                f"  [OK] {repo_id} | sha={info.sha[:10]} | files={len(siblings)} | "
                f"unet_fp32={has_fp32} | unet_fp16={has_fp16}"
            )
            any_ok = True
        except Exception as exc:
            print(f"  [FAIL] {repo_id}: {type(exc).__name__}: {exc}")
    return 0 if any_ok else 1


def spike_biggan() -> int:
    """Spike (a): test whether pytorch-pretrained-biggan loads biggan-deep-256 on this PyTorch."""
    print("\n--- Spike (a): BigGAN Loader Check ---")
    try:
        from pytorch_pretrained_biggan import (  # noqa: PLC0415
            BigGAN,
            one_hot_from_int,
            one_hot_from_names,
            truncated_noise_sample,
        )
    except Exception as exc:
        print(f"  [FAIL] Import error: {type(exc).__name__}: {exc}")
        return 1

    print("  Import OK: pytorch_pretrained_biggan")
    try:
        model = BigGAN.from_pretrained("biggan-deep-256")
        model.eval()
        z = torch.from_numpy(truncated_noise_sample(truncation=0.5, batch_size=1))

        try:
            _ = one_hot_from_names(["tiger"], batch_size=1)
            print("  [OK] one_hot_from_names works")
        except Exception as name_exc:
            print(
                f"  [NOTE] one_hot_from_names failed ({type(name_exc).__name__}: {name_exc}); "
                "use static ImageNet class-index table + one_hot_from_int instead."
            )

        c = torch.from_numpy(one_hot_from_int([292], batch_size=1))
        with torch.no_grad():
            out = model(z, c, 0.5)
        print(
            f"  [OK] Loaded biggan-deep-256 and ran CPU forward pass (class 292=tiger): "
            f"output shape={tuple(out.shape)}, range=({out.min():.2f}, {out.max():.2f})"
        )
        return 0
    except Exception as exc:
        print(f"  [FAIL] Load/forward failed: {type(exc).__name__}: {exc}")
        print(
            "  Fallback plan (Risk R1): use local directory models/biggan-deep-256/ "
            "(config.json + pytorch_model.bin) and/or vendored generator class."
        )
        return 1


def main() -> int:
    """CLI entrypoint for model prefetching and Milestone 0 spikes."""
    hf_home = _ensure_hf_env()

    parser = argparse.ArgumentParser(description="Prefetch models and run Milestone 0 spikes.")
    parser.add_argument("--list", action="store_true", help="List repos and sizes without download")
    parser.add_argument("--download", action="store_true", help="Download matched files to HF_HOME")
    parser.add_argument("--spike-biggan", action="store_true", help="Run Spike (a) BigGAN test")
    parser.add_argument("--spike-sd15", action="store_true", help="Run Spike (b) SD 1.5 repo check")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_SPECS.keys()),
        default=list(MODEL_SPECS.keys()),
        help="Subset of models for --list / --download",
    )
    args = parser.parse_args()

    print(f"HF_HOME = {hf_home}")
    if not any([args.list, args.download, args.spike_biggan, args.spike_sd15]):
        parser.print_help()
        return 0

    rc = 0
    if args.list:
        rc |= cmd_list(args.models)
    if args.spike_sd15:
        rc |= spike_sd15()
    if args.spike_biggan:
        rc |= spike_biggan()
    if args.download:
        rc |= cmd_download(args.models, hf_home)
    return rc


if __name__ == "__main__":
    sys.exit(main())
