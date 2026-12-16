"""Pure latent preparation matching ComfyUI's LTXVImgToVideoInplace semantics.

This module has no ComfyUI dependency so the standalone path can be tested
independently against a small, local reference implementation.
"""
from __future__ import annotations

import torch


def build_i2v_conditioning_latent(
    latent: torch.Tensor,
    encoded_image: torch.Tensor,
    strength: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Insert encoded image frames and create the corresponding denoise mask.

    The supported initial-latent contract is an unmasked empty LTX video latent,
    as used by the current no-reference-audio workflow.
    """
    if not isinstance(latent, torch.Tensor) or latent.ndim != 5:
        raise ValueError("latent_must_be_5d_tensor")
    if not isinstance(encoded_image, torch.Tensor) or encoded_image.ndim != 5:
        raise ValueError("encoded_image_must_be_5d_tensor")
    if not 0.0 <= float(strength) <= 1.0:
        raise ValueError("strength_must_be_between_zero_and_one")
    if latent.shape[0] != encoded_image.shape[0]:
        raise ValueError("image_latent_batch_mismatch")
    if latent.shape[1] != encoded_image.shape[1]:
        raise ValueError("image_latent_channel_mismatch")
    if latent.shape[-2:] != encoded_image.shape[-2:]:
        raise ValueError("image_latent_spatial_mismatch")
    if encoded_image.shape[2] <= 0 or encoded_image.shape[2] > latent.shape[2]:
        raise ValueError("image_latent_temporal_extent_invalid")

    samples = latent.clone()
    samples[:, :, :encoded_image.shape[2]] = encoded_image.to(
        device=samples.device, dtype=samples.dtype
    )
    noise_mask = torch.ones(
        (samples.shape[0], 1, samples.shape[2], 1, 1),
        dtype=torch.float32,
        device=samples.device,
    )
    noise_mask[:, :, :encoded_image.shape[2]] = 1.0 - float(strength)
    return {"samples": samples, "noise_mask": noise_mask}
