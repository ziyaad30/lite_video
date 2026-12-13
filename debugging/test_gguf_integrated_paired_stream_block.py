#!/usr/bin/env python
"""Integrated real-GGUF paired-stream transformer block diagnostic.

Executes the reviewed LTX paired-stream order with real block weights:
video self/text attention, audio self/text attention, simultaneous bidirectional
AV cross-attention from pre-cross snapshots, then video/audio FFNs. Inputs,
text context and timestep modulation are deterministic synthetic tensors.
This validates one integrated block, not production conditioning or 48-block
streaming.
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

from test_gguf_video_attn1 import DEFAULT_GGUF, cpu_values, index_block, linear_from_gguf, progress, snapshot
from test_gguf_video_block_prefix import attention as video_attention, find_block_parameter
from test_gguf_audio_block_prefix import (
    WIDTH as AUDIO_WIDTH, HEADS as AUDIO_HEADS, HEAD_DIM as AUDIO_HEAD_DIM,
    attention as audio_attention, audio_position_bounds, audio_split_rope,
)
from test_gguf_bidirectional_av_cross_attention import (
    cross_attention, temporal_bounds, av_modulation,
)
from test_gguf_video_audio_ffn import index_ffn, run_ffn

VIDEO_WIDTH = 4096
VIDEO_HEADS = 32
VIDEO_HEAD_DIM = 128
EPS = 1e-6


def _finite(*tensors):
    return all(bool(torch.isfinite(t).all().item()) for t in tensors)


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    if min(args.video_tokens, args.audio_tokens, args.context_tokens,
           args.frames, args.latent_height, args.latent_width) <= 0 or args.fps <= 0:
        raise ValueError("positive_geometry_required")
    if args.frames * args.latent_height * args.latent_width != args.video_tokens:
        raise ValueError("video_tokens_must_match_patch_geometry")
    path = Path(args.gguf)
    if not path.is_file():
        raise FileNotFoundError(str(path))

    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()
    gc.collect()
    reader = GGUFReader(str(path), "r")
    b = args.block

    # Index only this block's parameters. All payloads remain CPU/mmap-backed;
    # linear helpers stage individual matrices for each operation.
    v_sa = index_block(reader, b, "attn1"); v_sa.pop("_has_gate")
    v_ca = index_block(reader, b, "attn2"); v_ca.pop("_has_gate")
    a_sa = index_block(reader, b, "audio_attn1"); a_sa.pop("_has_gate")
    a_ca = index_block(reader, b, "audio_attn2"); a_ca.pop("_has_gate")
    a2v = index_block(reader, b, "audio_to_video_attn"); a2v.pop("_has_gate")
    v2a = index_block(reader, b, "video_to_audio_attn"); v2a.pop("_has_gate")
    v_ff = index_ffn(reader, b, "ff", VIDEO_WIDTH)
    a_ff = index_ffn(reader, b, "audio_ff", AUDIO_WIDTH)

    v_table = cpu_values(find_block_parameter(reader, b, "scale_shift_table"))
    a_table = cpu_values(find_block_parameter(reader, b, "audio_scale_shift_table"))
    v_prompt = cpu_values(find_block_parameter(reader, b, "prompt_scale_shift_table"))
    a_prompt = cpu_values(find_block_parameter(reader, b, "audio_prompt_scale_shift_table"))
    v_av_table = cpu_values(find_block_parameter(reader, b, "scale_shift_table_a2v_ca_video"))
    a_av_table = cpu_values(find_block_parameter(reader, b, "scale_shift_table_a2v_ca_audio"))
    expected = (
        (v_table, (9, VIDEO_WIDTH)), (a_table, (9, AUDIO_WIDTH)),
        (v_prompt, (2, VIDEO_WIDTH)), (a_prompt, (2, AUDIO_WIDTH)),
        (v_av_table, (5, VIDEO_WIDTH)), (a_av_table, (5, AUDIO_WIDTH)),
    )
    for tensor, shape in expected:
        if tuple(tensor.shape) != shape:
            raise RuntimeError("block_table_shape_mismatch:" + str(tuple(tensor.shape)))

    video = torch.randn((1, args.video_tokens, VIDEO_WIDTH), device=device, dtype=dtype)
    audio = torch.randn((1, args.audio_tokens, AUDIO_WIDTH), device=device, dtype=dtype)
    v_context = torch.randn((1, args.context_tokens, VIDEO_WIDTH), device=device, dtype=dtype)
    a_context = torch.randn((1, args.context_tokens, AUDIO_WIDTH), device=device, dtype=dtype)
    v_t = torch.randn((1, args.video_tokens, 9, VIDEO_WIDTH), device=device, dtype=dtype) * 0.01
    a_t = torch.randn((1, args.audio_tokens, 9, AUDIO_WIDTH), device=device, dtype=dtype) * 0.01
    v_av_scale_t = torch.zeros((1, 1, 4 * VIDEO_WIDTH), device=device, dtype=dtype)
    a_av_scale_t = torch.zeros((1, 1, 4 * AUDIO_WIDTH), device=device, dtype=dtype)
    v_av_gate_t = torch.zeros((1, 1, VIDEO_WIDTH), device=device, dtype=dtype)
    a_av_gate_t = torch.zeros((1, 1, AUDIO_WIDTH), device=device, dtype=dtype)

    # Real positional equations, small configurable diagnostic geometry.
    from ltx_video_rope import make_video_patch_position_grid, video_split_rope_frequencies
    from ltx_video_rope import apply_video_split_rope
    v_grid = make_video_patch_position_grid(
        args.frames, args.latent_height, args.latent_width, fps=args.fps,
        device=device, scale_factors=(args.temporal_scale, args.spatial_scale,
                                      args.spatial_scale), causal_fix=True)
    v_rope = video_split_rope_frequencies(
        v_grid, inner_dim=VIDEO_WIDTH, heads=VIDEO_HEADS, theta=10000.0,
        max_positions=(20.0, 2048.0, 2048.0),
        use_interval_midpoints=True, dtype=dtype)
    a_bounds = audio_position_bounds(args.audio_tokens, device)
    a_rope = audio_split_rope(a_bounds, dtype)
    v_bounds = temporal_bounds(args.frames, device, args.fps).repeat_interleave(\n        args.latent_height * args.latent_width, dim=2)
    v_av_rope = audio_split_rope(v_bounds, dtype)

    # Warm representative real projections and FFN GEMMs before baseline.
    for x, tensors, stem in (
        (video, v_sa, "to_q"), (video, v_ca, "to_q"),
        (audio, a_sa, "to_q"), (audio, a_ca, "to_q"),
        (video, a2v, "to_q"), (audio, v2a, "to_q"),
    ):
        warm = linear_from_gguf(x, tensors, stem, device); del warm
    for x, tensors, width in ((video, v_ff, VIDEO_WIDTH), (audio, a_ff, AUDIO_WIDTH)):
        warm = linear_from_gguf(x, tensors, "net.0.proj", device); del warm
        hidden = torch.randn((1, x.shape[1], 4 * width), device=device, dtype=dtype)
        warm = linear_from_gguf(hidden, tensors, "net.2", device); del warm, hidden

    del reader
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = snapshot()
    torch.cuda.reset_peak_memory_stats()
    progress("integrated_block_warmup_complete",
             baseline_allocated_bytes=baseline["allocated_bytes"],
             baseline_reserved_bytes=baseline["reserved_bytes"])
    stages = []

    def mark(name, *values):
        if not _finite(*values):
            raise RuntimeError("non_finite_stage:" + name)
        s = snapshot()
        stages.append({"stage": name, **s})
        progress(name, allocated_bytes=s["allocated_bytes"],
                 reserved_bytes=s["reserved_bytes"], free_bytes=s["free_bytes"])

    # 1. Video self-attention, AdaLN rows 0:3.
    mod = v_table[:3].to(device=device, dtype=dtype)[None, None] + v_t[:, :, :3]
    sh, sc, gate = mod.unbind(dim=2)
    qin = F.rms_norm(video, (VIDEO_WIDTH,), eps=EPS) * (1 + sc) + sh
    del mod, sh, sc
    out = video_attention(qin, qin, v_sa, tokens=args.video_tokens,
        context_tokens=args.video_tokens, device=device, rope_grid=v_grid,
        rope_config={"theta":10000.0,"max_positions":(20.0,2048.0,2048.0)})
    video = video + out * gate
    del qin, out, gate
    mark("video_self_attention", video)

    # 2. Video text cross-attention, prompt KV modulation and AdaLN rows 6:9.
    mod = v_table[6:9].to(device=device, dtype=dtype)[None, None] + v_t[:, :, 6:9]
    sh, sc, gate = mod.unbind(dim=2)
    qin = F.rms_norm(video, (VIDEO_WIDTH,), eps=EPS) * (1 + sc) + sh
    del mod, sh, sc
    pm = v_prompt.to(device=device, dtype=dtype)[None, None]
    psh, psc = pm.unbind(dim=2)
    ctx = v_context * (1 + psc) + psh
    del pm, psh, psc
    out = video_attention(qin, ctx, v_ca, tokens=args.video_tokens,
        context_tokens=args.context_tokens, device=device)
    video = video + out * gate
    del qin, ctx, out, gate
    mark("video_text_cross_attention", video)

    # 3. Audio self-attention, causal 1D RoPE and AdaLN rows 0:3.
    mod = a_table[:3].to(device=device, dtype=dtype)[None, None] + a_t[:, :, :3]
    sh, sc, gate = mod.unbind(dim=2)
    qin = F.rms_norm(audio, (AUDIO_WIDTH,), eps=EPS) * (1 + sc) + sh
    del mod, sh, sc
    out = audio_attention(qin, qin, a_sa, tokens=args.audio_tokens,
        context_tokens=args.audio_tokens, device=device, rope_frequencies=a_rope)
    audio = audio + out * gate
    del qin, out, gate
    mark("audio_self_attention", audio)

    # 4. Audio text cross-attention.
    mod = a_table[6:9].to(device=device, dtype=dtype)[None, None] + a_t[:, :, 6:9]
    sh, sc, gate = mod.unbind(dim=2)
    qin = F.rms_norm(audio, (AUDIO_WIDTH,), eps=EPS) * (1 + sc) + sh
    del mod, sh, sc
    pm = a_prompt.to(device=device, dtype=dtype)[None, None]
    psh, psc = pm.unbind(dim=2)
    ctx = a_context * (1 + psc) + psh
    del pm, psh, psc
    out = audio_attention(qin, ctx, a_ca, tokens=args.audio_tokens,
        context_tokens=args.context_tokens, device=device)
    audio = audio + out * gate
    del qin, ctx, out, gate
    mark("audio_text_cross_attention", audio)

    # 5. Simultaneous AV attention: snapshot both streams before either update.
    video_pre = video
    audio_pre = audio
    v_scale, v_shift, a2v_gate = av_modulation(
        v_av_table, v_av_scale_t, v_av_gate_t, slice(0,2), device, dtype)
    a_scale, a_shift, _ = av_modulation(
        a_av_table, a_av_scale_t, a_av_gate_t, slice(0,2), device, dtype)
    qin = F.rms_norm(video_pre, (VIDEO_WIDTH,), eps=EPS) * (1+v_scale) + v_shift
    kv = F.rms_norm(audio_pre, (AUDIO_WIDTH,), eps=EPS) * (1+a_scale) + a_shift
    del v_scale, v_shift, a_scale, a_shift
    out = cross_attention(qin, kv, a2v, v_av_rope, a_rope, device)
    video_after = video_pre + out * a2v_gate
    del qin, kv, out, a2v_gate
    mark("audio_to_video_cross_attention", video_after, audio_pre)

    a_scale, a_shift, v2a_gate = av_modulation(
        a_av_table, a_av_scale_t, a_av_gate_t, slice(2,4), device, dtype)
    v_scale, v_shift, _ = av_modulation(
        v_av_table, v_av_scale_t, v_av_gate_t, slice(2,4), device, dtype)
    qin = F.rms_norm(audio_pre, (AUDIO_WIDTH,), eps=EPS) * (1+a_scale) + a_shift
    kv = F.rms_norm(video_pre, (VIDEO_WIDTH,), eps=EPS) * (1+v_scale) + v_shift
    del a_scale, a_shift, v_scale, v_shift
    out = cross_attention(qin, kv, v2a, a_rope, v_av_rope, device)
    audio_after = audio_pre + out * v2a_gate
    del qin, kv, out, v2a_gate
    del video_pre, audio_pre
    video, audio = video_after, audio_after
    del video_after, audio_after
    mark("bidirectional_av_cross_attention", video, audio)

    # 6. Video FFN (rows 3:6).
    mod = v_table[3:6].to(device=device, dtype=dtype)[None, None] + v_t[:, :, 3:6]
    sh, sc, gate = mod.unbind(dim=2)
    scaled = F.rms_norm(video, (VIDEO_WIDTH,), eps=EPS) * (1+sc) + sh
    del mod, sh, sc, v_t
    out = run_ffn(scaled, v_ff, device)
    video_next = video + out * gate
    del scaled, out, gate, video, v_ff, v_table, v_context, v_sa, v_ca
    mark("video_ffn", video_next)

    # 7. Audio FFN (rows 3:6).
    mod = a_table[3:6].to(device=device, dtype=dtype)[None, None] + a_t[:, :, 3:6]
    sh, sc, gate = mod.unbind(dim=2)
    scaled = F.rms_norm(audio, (AUDIO_WIDTH,), eps=EPS) * (1+sc) + sh
    del mod, sh, sc, a_t
    out = run_ffn(scaled, a_ff, device)
    audio_next = audio + out * gate
    del scaled, out, gate, audio, a_ff, a_table, a_context, a_sa, a_ca
    mark("audio_ffn", video_next, audio_next)

    finite = _finite(video_next, audio_next)
    checksum = float(video_next.float().sum().item() + audio_next.float().sum().item())
    shapes = [list(video_next.shape), list(audio_next.shape)]
    del video_next, audio_next, v_grid, v_rope, a_bounds, a_rope, v_bounds, v_av_rope
    del v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t
    del v_av_table, a_av_table
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after = snapshot()
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    released = after["allocated_bytes"] <= baseline["allocated_bytes"] + 2 * 1024 * 1024
    return {
        "status": "ok" if finite and released else "error",
        "test": "gguf_integrated_paired_stream_block",
        "real_gguf_weights": True,
        "real_full_transformer_block": True,
        "production_conditioning": False,
        "executed": [
            "video_self_attention_adaln_residual",
            "video_text_cross_attention_adaln_residual",
            "audio_self_attention_1d_rope_adaln_residual",
            "audio_text_cross_attention_adaln_residual",
            "bidirectional_av_cross_attention_from_pre_cross_snapshots",
            "video_ffn_adaln_gelu_gated_residual",
            "audio_ffn_adaln_gelu_gated_residual",
        ],
        "synthetic_inputs": [
            "video_tokens", "audio_tokens", "video_text_context",
            "audio_text_context", "video_timestep_modulation",
            "audio_timestep_modulation", "av_timestep_modulation",
        ],
        "block": b, "video_tokens": args.video_tokens,
        "audio_tokens": args.audio_tokens, "context_tokens": args.context_tokens,
        "position_geometry": [args.frames,args.latent_height,args.latent_width],
        "dtype": str(dtype), "output_shapes": shapes,
        "cuda_device": torch.cuda.get_device_name(device),
        "baseline": baseline, "stages": stages, "after_cleanup": after,
        "peak_allocated_bytes": peak_alloc, "peak_reserved_bytes": peak_reserved,
        "allocations_released": released, "output_finite": finite,
        "checksum": round(checksum,6),
        "elapsed_seconds": round(time.perf_counter()-args.started,3),
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf",nargs="?",default=DEFAULT_GGUF)
    p.add_argument("--block",type=int,default=1)
    p.add_argument("--video-tokens",type=int,default=8)
    p.add_argument("--audio-tokens",type=int,default=8)
    p.add_argument("--context-tokens",type=int,default=1024)
    p.add_argument("--frames",type=int,default=2)
    p.add_argument("--latent-height",type=int,default=2)
    p.add_argument("--latent-width",type=int,default=2)
    p.add_argument("--fps",type=float,default=24.0)
    p.add_argument("--temporal-scale",type=int,default=8)
    p.add_argument("--spatial-scale",type=int,default=32)
    p.add_argument("--seed",type=int,default=1234)
    a=p.parse_args(); a.started=time.perf_counter()
    try:
        result=run(a)
        print(json.dumps(result,separators=(",",":")))
        if result["status"]!="ok": raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        if torch.cuda.is_available():
            try: torch.cuda.synchronize(); torch.cuda.empty_cache()
            except Exception: pass
        print(json.dumps({"status":"error","test":"gguf_integrated_paired_stream_block",
            "error_type":type(exc).__name__,"error":str(exc)[:220]},separators=(",",":")))
        raise SystemExit(1)


if __name__=="__main__":
    main()
