#!/usr/bin/env python
"""Run the real-GGUF audio self/text-attention prefix with 1D temporal RoPE.

Uses the selected block's actual audio attention and modulation weights.
Audio tokens, text context, and timestep modulation are deterministic synthetic
inputs. The test covers audio self-attention + text cross-attention only; AV
cross-attention and both FFNs remain outside its scope.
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

from pipelines.runtime.video_attn1 import (
    DEFAULT_GGUF, cpu_values, index_block, linear_from_gguf, progress, snapshot,
)

WIDTH = 2048
HEADS = 32
HEAD_DIM = 64
NORM_EPS = 1e-6
ROPE_THETA = 10000.0
ROPE_MAX_POS = 20.0
AUDIO_SAMPLE_RATE = 16000
AUDIO_HOP_LENGTH = 160
AUDIO_DOWNSAMPLE = 4


def find_block_parameter(reader, block: int, name: str):
    target = f"transformer_blocks.{block}.{name}"
    for tensor in reader.tensors:
        if str(tensor.name) == target:
            return tensor
    raise RuntimeError("missing_parameter:" + target)


def audio_position_bounds(tokens: int, device: torch.device, *, start_index: int = 0) -> torch.Tensor:
    """AudioPatchifier timing: causal latent-frame bounds in seconds."""
    if start_index < 0:
        raise ValueError("audio_start_index_must_be_non_negative")
    latent = torch.arange(tokens + 1, dtype=torch.float32, device=device) + int(start_index)
    mel = (latent * AUDIO_DOWNSAMPLE + 1 - AUDIO_DOWNSAMPLE).clamp(min=0)
    seconds = mel * AUDIO_HOP_LENGTH / AUDIO_SAMPLE_RATE
    starts, ends = seconds[:-1], seconds[1:]
    return torch.stack((starts, ends), dim=-1).view(1, 1, tokens, 2)


def audio_split_rope(bounds: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent 1D specialization of the model's split-RoPE equations."""
    midpoint = (bounds[..., 0] + bounds[..., 1]) * 0.5
    fractional = midpoint.squeeze(1) / ROPE_MAX_POS
    frequency_count = WIDTH // (2 * 1)
    exponent = torch.linspace(0.0, 1.0, frequency_count,
                              device=bounds.device, dtype=torch.float32)
    indices = (ROPE_THETA ** exponent) * (torch.pi / 2.0)
    # [B,T,F], equivalent to the model's [B,T,F,1] transpose+flatten
    # specialization for a single temporal position axis.
    freqs = indices * (fractional.unsqueeze(-1) * 2.0 - 1.0)
    expected = WIDTH // 2
    if freqs.shape[-1] > expected:
        raise RuntimeError("audio_rope_frequency_overflow")
    pad = expected - freqs.shape[-1]
    cos = freqs.cos()
    sin = freqs.sin()
    if pad:
        cos = torch.cat((torch.ones_like(cos[..., :pad]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[..., :pad]), sin), dim=-1)
    batch, tokens, _ = cos.shape
    cos = cos.reshape(batch, tokens, HEADS, -1).transpose(1, 2).to(dtype)
    sin = sin.reshape(batch, tokens, HEADS, -1).transpose(1, 2).to(dtype)
    return cos, sin


def apply_split_rope(x: torch.Tensor, frequencies: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = frequencies
    halves = x.reshape(*x.shape[:-1], 2, x.shape[-1] // 2)
    first, second = halves.unbind(dim=-2)
    rotated = torch.stack((first * cos - second * sin,
                           second * cos + first * sin), dim=-2)
    return rotated.flatten(-2)


def attention(x, context, tensors, *, tokens, context_tokens, device,
              rope_frequencies=None):
    q = linear_from_gguf(x, tensors, "to_q", device)
    k = linear_from_gguf(context, tensors, "to_k", device)
    v = linear_from_gguf(context, tensors, "to_v", device)
    qn = cpu_values(tensors["q_norm.weight"]).to(device=device, dtype=x.dtype)
    kn = cpu_values(tensors["k_norm.weight"]).to(device=device, dtype=x.dtype)
    q = F.rms_norm(q, (WIDTH,), weight=qn, eps=NORM_EPS)
    k = F.rms_norm(k, (WIDTH,), weight=kn, eps=NORM_EPS)
    del qn, kn
    q = q.view(1, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    k = k.view(1, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    v = v.view(1, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    if rope_frequencies is not None:
        q = apply_split_rope(q, rope_frequencies)
        k = apply_split_rope(k, rope_frequencies)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    y = y.transpose(1, 2).contiguous().view(1, tokens, WIDTH)
    del q, k, v
    if "to_gate_logits.weight" in tensors:
        gate = linear_from_gguf(x, tensors, "to_gate_logits", device)
        y = y.view(1, tokens, HEADS, HEAD_DIM) * (2.0 * torch.sigmoid(gate)).unsqueeze(-1)
        y = y.reshape(1, tokens, WIDTH)
        del gate
    return linear_from_gguf(y, tensors, "to_out.0", device)


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    if min(args.tokens, args.context_tokens) <= 0:
        raise ValueError("token_counts_must_be_positive")
    path = Path(args.gguf)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()
    gc.collect()
    reader = GGUFReader(str(path), "r")
    audio_sa = index_block(reader, args.block, "audio_attn1")
    audio_sa.pop("_has_gate")
    audio_ca = index_block(reader, args.block, "audio_attn2")
    audio_ca.pop("_has_gate")
    block_table = cpu_values(find_block_parameter(reader, args.block, "audio_scale_shift_table"))
    prompt_table = cpu_values(find_block_parameter(reader, args.block, "audio_prompt_scale_shift_table"))
    if tuple(block_table.shape) != (9, WIDTH):
        raise RuntimeError("unexpected_audio_scale_shift_table_shape:" + str(tuple(block_table.shape)))
    if tuple(prompt_table.shape) != (2, WIDTH):
        raise RuntimeError("unexpected_audio_prompt_scale_shift_table_shape:" + str(tuple(prompt_table.shape)))

    x = torch.randn((1, args.tokens, WIDTH), device=device, dtype=dtype)
    context = torch.randn((1, args.context_tokens, WIDTH), device=device, dtype=dtype)
    timestep = torch.randn((1, args.tokens, 9, WIDTH), device=device, dtype=dtype) * 0.01
    bounds = audio_position_bounds(args.tokens, device)
    rope_frequencies = audio_split_rope(bounds, dtype)

    warm = linear_from_gguf(x, audio_sa, "to_q", device)
    del warm
    warm = linear_from_gguf(x, audio_ca, "to_q", device)
    del warm
    del reader
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = snapshot()
    torch.cuda.reset_peak_memory_stats()
    progress("warmup_complete", baseline_allocated_bytes=baseline["allocated_bytes"])

    sa_mod = (block_table[:3].to(device=device, dtype=dtype)[None, None]
              + timestep[:, :, :3, :])
    shift_sa, scale_sa, gate_sa = sa_mod.unbind(dim=2)
    sa_input = F.rms_norm(x, (WIDTH,), eps=NORM_EPS) * (1.0 + scale_sa) + shift_sa
    del sa_mod, shift_sa, scale_sa
    sa_out = attention(sa_input, sa_input, audio_sa, tokens=args.tokens,
                       context_tokens=args.tokens, device=device,
                       rope_frequencies=rope_frequencies)
    x = x + sa_out * gate_sa
    del sa_input, sa_out, gate_sa
    sa_memory = snapshot()
    progress("audio_self_attention_residual_complete",
             allocated_bytes=sa_memory["allocated_bytes"],
             reserved_bytes=sa_memory["reserved_bytes"])

    ca_mod = (block_table[6:9].to(device=device, dtype=dtype)[None, None]
              + timestep[:, :, 6:9, :])
    shift_q, scale_q, gate_q = ca_mod.unbind(dim=2)
    x_normed = F.rms_norm(x, (WIDTH,), eps=NORM_EPS)
    q_input = x_normed * (1.0 + scale_q) + shift_q
    del ca_mod, shift_q, scale_q, x_normed
    kv_mod = prompt_table.to(device=device, dtype=dtype)[None, None]
    shift_kv, scale_kv = kv_mod.unbind(dim=2)
    context_mod = context * (1.0 + scale_kv) + shift_kv
    del kv_mod, shift_kv, scale_kv
    ca_out = attention(q_input, context_mod, audio_ca, tokens=args.tokens,
                       context_tokens=args.context_tokens, device=device)
    x = x + ca_out * gate_q
    del q_input, context_mod, ca_out, gate_q, timestep
    if not bool(torch.isfinite(x).all().item()):
        raise RuntimeError("non_finite_audio_prefix_output")
    checksum = float(x.float().sum().item())
    output_shape = list(x.shape)
    del x, context, bounds, rope_frequencies, audio_sa, audio_ca
    del block_table, prompt_table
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
        "test": "gguf_audio_block_prefix",
        "real_gguf_weights": True,
        "real_full_transformer_block": False,
        "executed": ["audio_self_attention_1d_rope_adaln_residual",
                     "audio_text_cross_attention_adaln_residual"],
        "omitted": ["video_stream", "bidirectional_AV_cross_attention",
                    "video_FFN", "audio_FFN"],
        "synthetic_inputs": ["audio_tokens", "text_context", "timestep_modulation"],
        "audio_position_source": "causal_audio_patchifier_bounds",
        "audio_rope": {"type": "split", "theta": ROPE_THETA,
                       "max_positions": [ROPE_MAX_POS],
                       "frequency_count": WIDTH // 2},
        "block": args.block,
        "tokens": args.tokens,
        "context_tokens": args.context_tokens,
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
        print(json.dumps({"status": "error", "test": "gguf_audio_block_prefix",
                          "error_type": type(exc).__name__, "error": str(exc)[:200]},
                         separators=(",", ":")))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
