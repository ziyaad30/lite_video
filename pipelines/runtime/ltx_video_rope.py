"""Independent LTX video split-RoPE implementation for the low-VRAM diagnostics.

The position grid is supplied explicitly as [B, 3, T, 2] (t/y/x interval
endpoints). This module does not load model weights or depend on upstream code.
"""
from __future__ import annotations

import math
import torch


def make_video_position_grid(tokens: int, device: torch.device, *,
                             temporal: float = 0.0,
                             height: float = 0.0,
                             width_start: float = 0.0,
                             width_step: float = 1.0) -> torch.Tensor:
    if tokens <= 0:
        raise ValueError("tokens_must_be_positive")
    x = width_start + torch.arange(tokens, device=device, dtype=torch.float32) * width_step
    grid = torch.empty((1, 3, tokens, 2), device=device, dtype=torch.float32)
    for axis, value in enumerate((temporal, height)):
        grid[:, axis, :, 0] = value
        grid[:, axis, :, 1] = value
    grid[:, 2, :, 0] = x
    grid[:, 2, :, 1] = x
    return grid


def make_video_patch_position_grid(frames: int, latent_height: int, latent_width: int, *,
                                    fps: float, device: torch.device,
                                    scale_factors: tuple[int, int, int] = (8, 32, 32),
                                    causal_fix: bool = True,
                                     temporal_start_index: int = 0) -> torch.Tensor:
    """Build LTX video RoPE bounds from latent geometry in patchify token order.

    This models the standard patch_size=1 video patchifier: tokens are ordered
    frame-major, then latent row, then latent column. Bounds are mapped to
    pixel-space coordinates, causal time is corrected, and time is expressed
    in seconds before RoPE midpoint evaluation.
    """
    if min(frames, latent_height, latent_width) <= 0 or fps <= 0 or temporal_start_index < 0:
        raise ValueError("positive_video_geometry_and_fps_required")
    if len(scale_factors) != 3 or any(int(v) <= 0 for v in scale_factors):
        raise ValueError("scale_factors_must_be_three_positive_integers")
    time_scale, height_scale, width_scale = (int(v) for v in scale_factors)
    t, y, x = torch.meshgrid(
        torch.arange(0, frames, device=device, dtype=torch.float32) + int(temporal_start_index),
        torch.arange(0, latent_height, device=device, dtype=torch.float32),
        torch.arange(0, latent_width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    starts = torch.stack((t, y, x), dim=0)
    ends = starts + 1.0
    bounds = torch.stack((starts, ends), dim=-1)
    bounds = bounds.reshape(3, frames * latent_height * latent_width, 2)
    scales = torch.tensor((time_scale, height_scale, width_scale),
                          device=device, dtype=torch.float32).view(3, 1, 1)
    pixel_bounds = bounds * scales
    if causal_fix:
        pixel_bounds[0] = (pixel_bounds[0] + 1.0 - time_scale).clamp(min=0.0)
    pixel_bounds[0] /= float(fps)
    return pixel_bounds.unsqueeze(0)


def video_split_rope_frequencies(position_grid: torch.Tensor, *,
                                 inner_dim: int = 4096,
                                 heads: int = 32,
                                 theta: float = 10000.0,
                                 max_positions: tuple[float, float, float] = (20.0, 2048.0, 2048.0),
                                 use_interval_midpoints: bool = True,
                                 dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if position_grid.ndim != 4 or position_grid.shape[1] != 3 or position_grid.shape[-1] != 2:
        raise ValueError("position_grid_must_have_shape_[B,3,T,2]")
    if len(max_positions) != 3 or any(float(v) <= 0 for v in max_positions):
        raise ValueError("max_positions_must_be_three_positive_values")
    if theta <= 1.0:
        raise ValueError("theta_must_be_greater_than_one")
    if inner_dim <= 0 or heads <= 0 or inner_dim % heads or inner_dim // (2 * len(max_positions)) <= 0:
        raise ValueError("inner_dim_incompatible_with_rope_axes_or_heads")
    batch, _, tokens, _ = position_grid.shape
    positions = position_grid.mean(dim=-1) if use_interval_midpoints else position_grid[..., 0]
    scales = torch.tensor(max_positions, device=position_grid.device, dtype=torch.float32)
    normalized = positions.float() / scales.view(1, 3, 1)
    axis_frequency_count = inner_dim // (2 * 3)
    exponent = torch.linspace(0.0, 1.0, axis_frequency_count,
                              device=position_grid.device, dtype=torch.float32)
    base = torch.pow(torch.tensor(theta, device=position_grid.device), exponent) * (math.pi / 2.0)
    # LTX orders the flattened phase grid as [token, frequency, axis],
    # not [token, axis, frequency]. This ordering determines which rotary
    # frequency is assigned to each feature pair.
    phase = ((normalized.permute(0, 2, 1) * 2.0 - 1.0).unsqueeze(-1)
             * base.view(1, 1, 1, -1))
    phase = phase.transpose(-1, -2).reshape(batch, tokens, -1)
    cos = phase.cos()
    sin = phase.sin()
    expected = inner_dim // 2
    pad = expected - cos.shape[-1]
    if pad < 0:
        raise RuntimeError("rope_frequency_overflow")
    if pad:
        cos = torch.cat((torch.ones_like(cos[..., :pad]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[..., :pad]), sin), dim=-1)
    per_head = (inner_dim // 2) // heads
    cos = cos.reshape(batch, tokens, heads, per_head).transpose(1, 2)
    sin = sin.reshape(batch, tokens, heads, per_head).transpose(1, 2)
    if dtype is not None:
        cos, sin = cos.to(dtype), sin.to(dtype)
    return cos, sin


def apply_video_split_rope(tensor: torch.Tensor,
                           frequencies: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    if tensor.ndim != 4:
        raise ValueError("attention_tensor_must_have_shape_[B,H,T,D]")
    cos, sin = frequencies
    if cos.shape != sin.shape or cos.ndim != 4:
        raise ValueError("invalid_rope_frequency_shapes")
    if tensor.shape[:3] != cos.shape[:3] or tensor.shape[-1] != cos.shape[-1] * 2:
        raise ValueError("rope_frequency_shape_mismatch")
    half = tensor.shape[-1] // 2
    first, second = tensor[..., :half], tensor[..., half:]
    return torch.cat((first * cos - second * sin,
                      second * cos + first * sin), dim=-1)
