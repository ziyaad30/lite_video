#!/usr/bin/env python
"""Real-GGUF bidirectional audio/video cross-attention diagnostic.

Uses actual AV attention projections, norms, optional gates, output projections,
and AV AdaLN tables from one transformer block. Activations, timestep-derived
modulations, and temporal coordinates are deterministic synthetic inputs.
Both directions consume the same pre-cross snapshots, matching block semantics.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from gguf import GGUFReader

from pipelines.runtime.video_attn1 import (
    DEFAULT_GGUF, cpu_values, index_block, linear_from_gguf, progress, snapshot,
)
from pipelines.runtime.audio_block_prefix import (
    audio_position_bounds, audio_split_rope, apply_split_rope,
)

INNER = 2048
HEADS = 32
HEAD_DIM = 64
EPS = 1e-6


def find_tensor(reader, block: int, name: str):
    target = f"transformer_blocks.{block}.{name}"
    for tensor in reader.tensors:
        if str(tensor.name) == target:
            return tensor
    raise RuntimeError("missing_parameter:" + target)


def temporal_bounds(tokens: int, device: torch.device, fps: float, *, start_index: int = 0) -> torch.Tensor:
    if start_index < 0:
        raise ValueError("video_start_index_must_be_non_negative")
    latent = torch.arange(tokens + 1, device=device, dtype=torch.float32) + int(start_index)
    # Video latent temporal scale 8 with causal first-frame correction.
    seconds = (latent * 8.0 + 1.0 - 8.0).clamp(min=0.0) / fps
    return torch.stack((seconds[:-1], seconds[1:]), dim=-1).view(1, 1, tokens, 2)


def cross_attention(query: torch.Tensor, context: torch.Tensor, tensors: dict,
                    q_pe, k_pe, device: torch.device) -> torch.Tensor:
    q = linear_from_gguf(query, tensors, "to_q", device)
    k = linear_from_gguf(context, tensors, "to_k", device)
    v = linear_from_gguf(context, tensors, "to_v", device)
    qn = cpu_values(tensors["q_norm.weight"]).to(device=device, dtype=query.dtype)
    kn = cpu_values(tensors["k_norm.weight"]).to(device=device, dtype=query.dtype)
    q = F.rms_norm(q, (INNER,), weight=qn, eps=EPS)
    k = F.rms_norm(k, (INNER,), weight=kn, eps=EPS)
    del qn, kn
    q = q.view(1, query.shape[1], HEADS, HEAD_DIM).transpose(1, 2)
    k = k.view(1, context.shape[1], HEADS, HEAD_DIM).transpose(1, 2)
    v = v.view(1, context.shape[1], HEADS, HEAD_DIM).transpose(1, 2)
    q = apply_split_rope(q, q_pe)
    k = apply_split_rope(k, k_pe)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    y = y.transpose(1, 2).contiguous().view(1, query.shape[1], INNER)
    del q, k, v
    if "to_gate_logits.weight" in tensors:
        gate = linear_from_gguf(query, tensors, "to_gate_logits", device)
        y = y.view(1, query.shape[1], HEADS, HEAD_DIM)
        y = y * (2.0 * torch.sigmoid(gate)).unsqueeze(-1)
        y = y.reshape(1, query.shape[1], INNER)
        del gate
    return linear_from_gguf(y, tensors, "to_out.0", device)


def av_modulation(table: torch.Tensor, scale_t: torch.Tensor, gate_t: torch.Tensor,
                  rows: slice, device: torch.device, dtype: torch.dtype):
    # The first four table rows pair with a 4*width scale/shift timestep vector.
    base = table[:4].to(device=device, dtype=dtype)
    mod = scale_t.reshape(1, -1, 4, table.shape[-1])[:, :, rows, :]
    scale, shift = (base[rows][None, None] + mod).unbind(dim=2)
    gate = table[4].to(device=device, dtype=dtype)[None, None] + gate_t
    return scale, shift, gate


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    if min(args.video_tokens, args.audio_tokens) <= 0 or args.fps <= 0:
        raise ValueError("positive_token_counts_and_fps_required")
    path = Path(args.gguf)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()
    gc.collect()
    reader = GGUFReader(str(path), "r")
    a2v = index_block(reader, args.block, "audio_to_video_attn")
    a2v.pop("_has_gate")
    v2a = index_block(reader, args.block, "video_to_audio_attn")
    v2a.pop("_has_gate")
    video_table = cpu_values(find_tensor(reader, args.block, "scale_shift_table_a2v_ca_video"))
    audio_table = cpu_values(find_tensor(reader, args.block, "scale_shift_table_a2v_ca_audio"))
    if tuple(video_table.shape) != (5, 4096) or tuple(audio_table.shape) != (5, 2048):
        raise RuntimeError("unexpected_av_scale_shift_table_shape")

    video_pre = torch.randn((1, args.video_tokens, 4096), device=device, dtype=dtype)
    audio_pre = torch.randn((1, args.audio_tokens, 2048), device=device, dtype=dtype)
    # Cross-scale/shift modulation has four vectors; gate modulation has one.
    v_scale_t = torch.zeros((1, 1, 4 * 4096), device=device, dtype=dtype)
    a_scale_t = torch.zeros((1, 1, 4 * 2048), device=device, dtype=dtype)
    v_gate_t = torch.zeros((1, 1, 4096), device=device, dtype=dtype)
    a_gate_t = torch.zeros((1, 1, 2048), device=device, dtype=dtype)

    v_bounds = temporal_bounds(args.video_tokens, device, args.fps)
    a_bounds = audio_position_bounds(args.audio_tokens, device)
    v_pe = audio_split_rope(v_bounds, dtype)
    a_pe = audio_split_rope(a_bounds, dtype)

    # Warm exact projection kernels before measuring transient block allocations.
    warm = linear_from_gguf(video_pre, a2v, "to_q", device)
    del warm
    warm = linear_from_gguf(audio_pre, v2a, "to_q", device)
    del warm
    del reader
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = snapshot()
    torch.cuda.reset_peak_memory_stats()
    progress("av_cross_warmup_complete", baseline_allocated_bytes=baseline["allocated_bytes"])

    # A2V: video queries, audio keys/values. The query uses video modulation;
    # audio context uses the corresponding audio modulation. Rows 0:2.
    v_scale, v_shift, a2v_gate = av_modulation(
        video_table, v_scale_t, v_gate_t, slice(0, 2), device, dtype
    )
    a_scale, a_shift, _ = av_modulation(
        audio_table, a_scale_t, a_gate_t, slice(0, 2), device, dtype
    )
    a2v_q = F.rms_norm(video_pre, (4096,), eps=EPS) * (1.0 + v_scale) + v_shift
    a2v_kv = F.rms_norm(audio_pre, (2048,), eps=EPS) * (1.0 + a_scale) + a_shift
    del v_scale, v_shift, a_scale, a_shift
    a2v_out = cross_attention(a2v_q, a2v_kv, a2v, v_pe, a_pe, device)
    video_after = video_pre + a2v_out * a2v_gate
    del a2v_q, a2v_kv, a2v_out, a2v_gate
    a2v_mem = snapshot()
    progress("audio_to_video_complete", allocated_bytes=a2v_mem["allocated_bytes"],
             reserved_bytes=a2v_mem["reserved_bytes"])

    # V2A: audio queries, video keys/values. Critically, use video_pre,
    # not video_after, to preserve simultaneous bidirectional semantics.
    a_scale, a_shift, v2a_gate = av_modulation(
        audio_table, a_scale_t, a_gate_t, slice(2, 4), device, dtype
    )
    v_scale, v_shift, _ = av_modulation(
        video_table, v_scale_t, v_gate_t, slice(2, 4), device, dtype
    )
    v2a_q = F.rms_norm(audio_pre, (2048,), eps=EPS) * (1.0 + a_scale) + a_shift
    v2a_kv = F.rms_norm(video_pre, (4096,), eps=EPS) * (1.0 + v_scale) + v_shift
    del a_scale, a_shift, v_scale, v_shift
    v2a_out = cross_attention(v2a_q, v2a_kv, v2a, a_pe, v_pe, device)
    audio_after = audio_pre + v2a_out * v2a_gate
    del v2a_q, v2a_kv, v2a_out, v2a_gate, v_scale_t, a_scale_t, v_gate_t, a_gate_t

    finite = bool(torch.isfinite(video_after).all().item() and
                  torch.isfinite(audio_after).all().item())
    if not finite:
        raise RuntimeError("non_finite_av_cross_output")
    checksum = float(video_after.float().sum().item() + audio_after.float().sum().item())
    shapes = [list(video_after.shape), list(audio_after.shape)]
    del video_after, audio_after, video_pre, audio_pre, v_bounds, a_bounds, v_pe, a_pe
    del a2v, v2a, video_table, audio_table
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after = snapshot()
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    released = after["allocated_bytes"] <= baseline["allocated_bytes"] + 2 * 1024 * 1024
    return {
        "status": "ok" if released else "error",
        "test": "gguf_bidirectional_av_cross_attention",
        "real_gguf_weights": True,
        "real_full_transformer_block": False,
        "executed": ["audio_to_video_cross_attention_from_pre_cross_snapshots",
                     "video_to_audio_cross_attention_from_pre_cross_snapshots",
                     "per_modality_av_adaln_and_gated_residuals"],
        "synthetic_inputs": ["video_tokens", "audio_tokens",
                             "cross_scale_shift_timestep", "cross_gate_timestep",
                             "video_temporal_positions", "audio_temporal_positions"],
        "omitted": ["video_self_and_text_attention", "audio_self_and_text_attention",
                    "video_FFN", "audio_FFN"],
        "block": args.block,
        "video_tokens": args.video_tokens,
        "audio_tokens": args.audio_tokens,
        "dtype": str(dtype),
        "output_shapes": shapes,
        "cuda_device": torch.cuda.get_device_name(device),
        "baseline": baseline,
        "after_a2v": a2v_mem,
        "after_cleanup": after,
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_reserved,
        "allocations_released": released,
        "output_finite": finite,
        "checksum": round(checksum, 6),
        "elapsed_seconds": round(time.perf_counter() - args.started, 3),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    p.add_argument("--block", type=int, default=1)
    p.add_argument("--video-tokens", type=int, default=8)
    p.add_argument("--audio-tokens", type=int, default=8)
    p.add_argument("--fps", type=float, default=24.0)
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
        print(json.dumps({"status": "error", "test": "gguf_bidirectional_av_cross_attention",
                          "error_type": type(exc).__name__, "error": str(exc)[:200]},
                         separators=(",", ":")))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
