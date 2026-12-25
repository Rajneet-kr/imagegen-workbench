"""Pure latent-space interpolation, noise perturbation, and sweep utilities."""

from imagegen.latent.diffusion_interp import build_slerp_noise_latents, cfg_sweep_values
from imagegen.latent.gan_sweeps import (
    build_class_lerp_vectors,
    build_seed_slerp_vectors,
    plan_truncation_sweep,
)
from imagegen.latent.noise import inject_gaussian_noise, sample_standard_normal
from imagegen.latent.slerp import lerp, slerp, slerp_sequence
from imagegen.latent.vae_ops import (
    LatentFacts,
    build_noise_sweep_df,
    compute_latent_facts,
    render_difference_heatmap,
    render_latent_channel_grid,
    render_latent_histogram_fig,
    render_noise_sweep_fig,
)

__all__ = [
    "LatentFacts",
    "build_class_lerp_vectors",
    "build_noise_sweep_df",
    "build_seed_slerp_vectors",
    "build_slerp_noise_latents",
    "cfg_sweep_values",
    "compute_latent_facts",
    "inject_gaussian_noise",
    "lerp",
    "plan_truncation_sweep",
    "render_difference_heatmap",
    "render_latent_channel_grid",
    "render_latent_histogram_fig",
    "render_noise_sweep_fig",
    "sample_standard_normal",
    "slerp",
    "slerp_sequence",
]
