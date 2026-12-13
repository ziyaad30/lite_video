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
    x = torch.randn((1, heads, tokens, head_dim), device=device, dtype=dtype)
    y = apply_video_split_rope(x, (cos, sin))
    center = make_video_position_grid(tokens, device, temporal=10.0, height=1024.0, width_start=1024.0, width_step=0.0)
    cc, ss = video_split_rope_frequencies(center, inner_dim=inner_dim, heads=heads, dtype=dtype)
    identity = apply_video_split_rope(x, (cc, ss))
    norm_error = float((x.float().norm(dim=-1) - y.float().norm(dim=-1)).abs().max().item())
    identity_error = float((x.float() - identity.float()).abs().max().item())
    result = {
        "status": "ok" if y.shape == x.shape and torch.isfinite(y).all().item() and norm_error < 0.02 and identity_error < 0.02 else "error",
        "test": "ltx_video_split_rope",
        "device": str(device),
        "dtype": str(dtype),
        "input_shape": list(x.shape),
        "frequency_shape": list(cos.shape),
        "output_shape": list(y.shape),
        "finite": bool(torch.isfinite(y).all().item()),
        "max_norm_error": round(norm_error, 7),
        "center_position_identity_error": round(identity_error, 7),
    }
    print(json.dumps(result, separators=(",", ":")))
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
