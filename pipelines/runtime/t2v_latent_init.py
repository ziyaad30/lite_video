"""Seeded no-start T2V latent initialization shared by runtime and CPU tests."""
from __future__ import annotations

import torch


def initialize_t2v_noise(video_shape, audio_shape, seed, device, dtype):
    """Create the initial AV noise tensors and full-denoise video mask."""
    torch.manual_seed(int(seed))
    video_noise = torch.randn(tuple(video_shape), device=device, dtype=dtype)
    audio_noise = torch.randn(tuple(audio_shape), device=device, dtype=dtype)
    video_mask = torch.ones(
        (1, 1, *tuple(video_shape)[2:]), device=device, dtype=dtype
    )
    return video_noise, audio_noise, video_mask
