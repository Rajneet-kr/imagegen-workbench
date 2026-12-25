"""Shared string enumerations for imagegen-workbench contracts."""

from __future__ import annotations

from enum import StrEnum


class ModelId(StrEnum):
    """Registered generative and autoencoder model identifiers."""

    VAE_SD15 = "vae_sd15"
    VAE_SDXL_FIX = "vae_sdxl_fix"
    BIGGAN_DEEP_256 = "biggan_deep_256"
    SD15 = "sd15"
    SDXL_TURBO = "sdxl_turbo"


class Category(StrEnum):
    """Benchmark and synthesis evaluation categories."""

    PORTRAIT = "portrait"
    ARCHITECTURE = "architecture"
    TYPOGRAPHY = "typography"
    MULTI_OBJECT = "multi_object"
    WILDLIFE_LANDSCAPE = "wildlife_landscape"


class ProfileId(StrEnum):
    """Optimization profiles P0..P3 (cumulative NVIDIA/Diffusers knobs)."""

    P0 = "P0"
    P1B = "P1b"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


class SchedulerId(StrEnum):
    """Supported diffusion samplers."""

    DDIM = "ddim"
    EULER_A = "euler_a"
    DPMPP_2M = "dpmpp_2m"


class ManagerState(StrEnum):
    """Lifecycle states of the single-residency GPU ModelManager."""

    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    BUSY = "busy"
    EVICTING = "evicting"
    ERROR = "error"
