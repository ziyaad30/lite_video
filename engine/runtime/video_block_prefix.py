#!/usr/bin/env python
"""Exercise the real-GGUF video self-attention + text-cross-attention block prefix.

The block modulation and projection weights are read from the selected GGUF
block. Timestep modulation and activations are deterministic synthetic inputs.
This is intentionally only the video prefix; audio, AV cross-attention and FFN
remain outside this diagnostic.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from gguf import GGUFReader

from engine.runtime.test_gguf_video_attn1 import (
    DEFAULT_GGUF, WIDTH, HEADS, HEAD_DIM, cpu_values, index_block,
    linear_from_gguf, progress, snapshot,
)
from engine.runtime.ltx_video_rope import (
    make_video_patch_position_grid, video_split_rope_frequencies,
    apply_video_split_rope,
)


def find_block_parameter(reader, block: int, name: str):
    target = f"transformer_blocks.{block}.{name}"
    for tensor in reader.tensors:
        if str(tensor.name) == target:
            return tensor
    raise RuntimeError("missing_parameter:" + target)


def attention(x, context, tensors, *, tokens, context_tokens, device,
              rope_grid=None, rope_config=None, eps=1e-6):
    q = linear_from_gguf(x, tensors, "to_q", device)
    k = linear_from_gguf(context, tensors, "to_k", device)
    v = linear_from_gguf(context, tensors, "to_v", device)
    qn = cpu_values(tensors["q_norm.weight"]).to(device=device, dtype=x.dtype)
    kn = cpu_values(tensors["k_norm.weight"]).to(device=device, dtype=x.dtype)
    q = F.rms_norm(q, (WIDTH,), weight=qn, eps=eps)
    k = F.rms_norm(k, (WIDTH,), weight=kn, eps=eps)
    del qn, kn
    q = q.view(1, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    k = k.view(1, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    v = v.view(1, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    if rope_grid is not None:
        freqs = video_split_rope_frequencies(
            rope_grid, inner_dim=WIDTH, heads=HEADS,
            theta=rope_config["theta"],
            max_positions=rope_config["max_positions"],
            use_interval_midpoints=True, dtype=x.dtype)
        q = apply_video_split_rope(q, freqs)
        k = apply_video_split_rope(k, freqs)
        del freqs
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    y = y.transpose(1, 2).contiguous().view(1, tokens, WIDTH)
    del q, k, v
    if "to_gate_logits.weight" in tensors:
        gate = linear_from_gguf(x, tensors, "to_gate_logits", device)
        y = y.view(1, tokens, HEADS, HEAD_DIM) * (2.0 * torch.sigmoid(gate)).unsqueeze(-1)
        y = y.reshape(1, tokens, WIDTH)
        del gate
    return linear_from_gguf(y, tensors, "to_out.0", device)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    if min(args.tokens, args.context_tokens, args.frames, args.latent_height,
           args.latent_width) <= 0 or args.fps <= 0:
        raise ValueError("positive_geometry_required")
    if args.frames * args.latent_height * args.latent_width != args.tokens:
        raise ValueError("tokens_must_match_patch_geometry")
    path = Path(args.gguf)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()
    gc.collect()
    reader = GGUFReader(str(path), "r")
    video_sa = index_block(reader, args.block, "attn1")
    video_sa.pop("_has_gate")
    video_ca = index_block(reader, args.block, "attn2")
    video_ca.pop("_has_gate")
    block_table = cpu_values(find_block_parameter(reader, args.block, "scale_shift_table"))
    prompt_table = cpu_values(find_block_parameter(reader, args.block, "prompt_scale_shift_table"))
    if tuple(block_table.shape) != (9, WIDTH):
        raise RuntimeError("unexpected_scale_shift_table_shape:" + str(tuple(block_table.shape)))
    if tuple(prompt_table.shape) != (2, WIDTH):
        raise RuntimeError("unexpected_prompt_scale_shift_table_shape:" + str(tuple(prompt_table.shape)))

    x = torch.randn((1, args.tokens, WIDTH), device=device, dtype=dtype)
    context = torch.randn((1, args.context_tokens, WIDTH), device=device, dtype=dtype)
    # Nine per-token modulation vectors: self-attention (0:3), text attention
    # (6:9). FFN modulation (3:6) is intentionally not used in this prefix.
    timestep = torch.randn((1, args.tokens, 9, WIDTH), device=device, dtype=dtype) * 0.01
    grid = make_video_patch_position_grid(
        args.frames, args.latent_height, args.latent_width, fps=args.fps,
        device=device, scale_factors=(args.temporal_scale, args.spatial_scale,
                                      args.spatial_scale), causal_fix=True)
    rope_config = {"theta": 10000.0, "max_positions": (20.0, 2048.0, 2048.0)}

    # Warm both actual projection backends before the measured baseline.
    warm = linear_from_gguf(x, video_sa, "to_q", device)
    del warm
    warm = linear_from_gguf(x, video_ca, "to_q", device)
    del warm
    del reader
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = snapshot()
    torch.cuda.reset_peak_memory_stats()
    progress("warmup_complete", baseline_allocated_bytes=baseline["allocated_bytes"])

    # Video self-attention: norm -> AdaLN -> attention -> gated residual.
    sa_mod = (block_table[:3].to(device=device, dtype=dtype)[None, None]
              + timestep[:, :, :3, :])
    shift_sa, scale_sa, gate_sa = sa_mod.unbind(dim=2)
    sa_input = F.rms_norm(x, (WIDTH,), eps=1e-6) * (1.0 + scale_sa) + shift_sa
    del sa_mod, shift_sa, scale_sa
    sa_out = attention(sa_input, sa_input, video_sa, tokens=args.tokens,
                       context_tokens=args.tokens, device=device, rope_grid=grid,
                       rope_config=rope_config)
    x = x + sa_out * gate_sa
    del sa_input, sa_out, gate_sa
    sa_memory = snapshot()
    progress("video_self_attention_residual_complete",
             allocated_bytes=sa_memory["allocated_bytes"],
             reserved_bytes=sa_memory["reserved_bytes"])

    # Text cross-attention: post-SA RMSNorm, query AdaLN, static prompt K/V
    # modulation, attention, timestep gate, and residual.
    ca_mod = (block_table[6:9].to(device=device, dtype=dtype)[None, None]
              + timestep[:, :, 6:9, :])
    shift_q, scale_q, gate_q = ca_mod.unbind(dim=2)
    x_normed = F.rms_norm(x, (WIDTH,), eps=1e-6)
    q_input = x_normed * (1.0 + scale_q) + shift_q
    del ca_mod, shift_q, scale_q, x_normed
    kv_mod = prompt_table.to(device=device, dtype=dtype)[None, None]
    shift_kv, scale_kv = kv_mod.unbind(dim=2)
    context_mod = context * (1.0 + scale_kv) + shift_kv
    del kv_mod, shift_kv, scale_kv
    ca_out = attention(q_input, context_mod, video_ca, tokens=args.tokens,
                       context_tokens=args.context_tokens, device=device)
    x = x + ca_out * gate_q
    del q_input, context_mod, ca_out, gate_q, timestep, block_table, prompt_table
    if not bool(torch.isfinite(x).all().item()):
        raise RuntimeError("non_finite_video_prefix_output")
    checksum = float(x.float().sum().item())
    output_shape = list(x.shape)
    del x, context, grid, video_sa, video_ca
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after = snapshot()
    peak_allocated = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    released = after["allocated_bytes"] <= baseline["allocated_bytes"] + 2 * 1024 * 1024
    return {
        "status": "ok" if released else "error",
        "test": "gguf_video_block_prefix",
        "real_gguf_weights": True,
        "real_full_transformer_block": False,
        "executed": ["video_self_attention_adaln_residual",
                     "video_text_cross_attention_adaln_residual"],
        "omitted": ["audio_self_attention", "audio_text_cross_attention",
                    "bidirectional_AV_cross_attention", "video_FFN", "audio_FFN"],
        "synthetic_inputs": ["video_tokens", "text_context", "timestep_modulation"],
        "block": args.block,
        "tokens": args.tokens,
        "context_tokens": args.context_tokens,
        "position_geometry": [args.frames, args.latent_height, args.latent_width],
        "dtype": str(dtype),
        "output_shape": output_shape,
        "cuda_device": torch.cuda.get_device_name(device),
        "baseline": baseline,
        "after_self_attention": sa_memory,
        "after_cleanup": after,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "allocations_released": released,
        "output_finite": True,
        "checksum": round(checksum, 6),
        "elapsed_seconds": round(time.perf_counter() - args.started, 3),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    p.add_argument("--block", type=int, default=1)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--context-tokens", type=int, default=1024)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--latent-height", type=int, default=2)
    p.add_argument("--latent-width", type=int, default=2)
    p.add_argument("--fps", type=float, default=24.0)
    p.add_argument("--temporal-scale", type=int, default=8)
    p.add_argument("--spatial-scale", type=int, default=32)
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()
    a.started = time.perf_counter()
    try:
        result = run(a)
        print(json.dumps(result, separators=(",", ":")))
        if result["status"] != "ok":
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        print(json.dumps({"status": "error", "test": "gguf_video_block_prefix",
                          "error_type": type(exc).__name__, "error": str(exc)[:200]},
                         separators=(",", ":")))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
