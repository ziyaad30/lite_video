#!/usr/bin/env python
"""Small deterministic correctness and shape test for the independent video split-RoPE path."""
from __future__ import annotations
import json
import torch
from ltx_video_rope import make_video_position_grid, video_split_rope_frequencies, apply_video_split_rope


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokens, heads, head_dim, inner_dim = 8, 32, 128, 4096
    grid = make_video_position_grid(tokens, device)
    cos, sin = video_split_rope_frequencies(grid, inner_dim=inner_dim, heads=heads, dtype=dtype)

    # Independent equation-level reference: flatten [token, frequency, axis].
    positions = grid.mean(dim=-1)
    scales = torch.tensor((20.0, 2048.0, 2048.0), device=device)
    frequency_count = inner_dim // 6
    base = (10000.0 ** torch.linspace(0.0, 1.0, frequency_count, device=device)) * (torch.pi / 2.0)
    phase = (((positions.permute(0, 2, 1) / scales) * 2.0 - 1.0).unsqueeze(-1)
             * base.view(1, 1, 1, -1)).transpose(-1, -2).reshape(1, tokens, -1)
    pad = inner_dim // 2 - phase.shape[-1]
    expected_cos = torch.cat((torch.ones_like(phase[..., :pad]), phase.cos()), dim=-1)
    expected_sin = torch.cat((torch.zeros_like(phase[..., :pad]), phase.sin()), dim=-1)
    expected_cos = expected_cos.reshape(1, tokens, heads, -1).transpose(1, 2).to(dtype)
    expected_sin = expected_sin.reshape(1, tokens, heads, -1).transpose(1, 2).to(dtype)
    frequency_error = max(float((cos - expected_cos).abs().max().item()),
                          float((sin - expected_sin).abs().max().item()))

    x = torch.randn((1, heads, tokens, head_dim), device=device, dtype=dtype)
    y = apply_video_split_rope(x, (cos, sin))
    center = make_video_position_grid(tokens, device, temporal=10.0, height=1024.0, width_start=1024.0, width_step=0.0)
    cc, ss = video_split_rope_frequencies(center, inner_dim=inner_dim, heads=heads, dtype=dtype)
    identity = apply_video_split_rope(x, (cc, ss))
    norm_error = float((x.float().norm(dim=-1) - y.float().norm(dim=-1)).abs().max().item())
    identity_error = float((x.float() - identity.float()).abs().max().item())
    result = {
        "status": "ok" if y.shape == x.shape and torch.isfinite(y).all().item() and norm_error < 0.02 and identity_error < 0.02 and frequency_error < 0.001 else "error",
        "test": "ltx_video_split_rope",
        "device": str(device),
        "dtype": str(dtype),
        "input_shape": list(x.shape),
        "frequency_shape": list(cos.shape),
        "output_shape": list(y.shape),
        "finite": bool(torch.isfinite(y).all().item()),
        "max_norm_error": round(norm_error, 7),
        "center_position_identity_error": round(identity_error, 7),
        "frequency_reference_max_error": round(frequency_error, 7),
    }
    print(json.dumps(result, separators=(",", ":")))
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
