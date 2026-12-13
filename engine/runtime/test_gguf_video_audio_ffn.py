#!/usr/bin/env python
"""Run real-GGUF video and audio FFNs with block AdaLN and gated residuals.

Activations and timestep modulation are deterministic synthetic inputs. Both
FFN projection layers and per-modality scale/shift tables come from the chosen
GGUF transformer block. This is an FFN-stage diagnostic, not a full block.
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

from engine.runtime.test_gguf_video_attn1 import (
    DEFAULT_GGUF, cpu_values, linear_from_gguf, progress, snapshot,
)

VIDEO_WIDTH = 4096
AUDIO_WIDTH = 2048
FF_MULTIPLIER = 4
EPS = 1e-6


def find_tensor(reader, block: int, name: str):
    target = f"transformer_blocks.{block}.{name}"
    for tensor in reader.tensors:
        if str(tensor.name) == target:
            return tensor
    raise RuntimeError("missing_parameter:" + target)


def index_ffn(reader, block: int, module: str, width: int) -> dict:
    prefix = f"transformer_blocks.{block}.{module}."
    found = {}
    for tensor in reader.tensors:
        name = str(tensor.name)
        if name.startswith(prefix):
            found[name[len(prefix):]] = tensor
    required = (
        "net.0.proj.weight", "net.0.proj.bias",
        "net.2.weight", "net.2.bias",
    )
    missing = [name for name in required if name not in found]
    if missing:
        raise RuntimeError("missing_ffn_parameters:" + module + ":" + ",".join(missing))
    expected = {
        "net.0.proj.weight": (FF_MULTIPLIER * width, width),
        "net.0.proj.bias": (FF_MULTIPLIER * width,),
        "net.2.weight": (width, FF_MULTIPLIER * width),
        "net.2.bias": (width,),
    }
    for name, shape in expected.items():
        actual = tuple(reversed([int(x) for x in found[name].shape]))
        if actual != shape:
            raise RuntimeError(
                f"ffn_shape_mismatch:{module}:{name}:{actual}:expected:{shape}"
            )
    return found


def run_ffn(x: torch.Tensor, tensors: dict, device) -> torch.Tensor:
    hidden = linear_from_gguf(x, tensors, "net.0.proj", device)
    hidden = F.gelu(hidden, approximate="tanh")
    del x
    output = linear_from_gguf(hidden, tensors, "net.2", device)
    del hidden
    return output


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    if args.tokens <= 0 or args.audio_tokens <= 0:
        raise ValueError("positive_token_counts_required")
    path = Path(args.gguf)
    if not path.is_file():
        raise FileNotFoundError(str(path))

    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()
    gc.collect()
    reader = GGUFReader(str(path), "r")

    video_ff = index_ffn(reader, args.block, "ff", VIDEO_WIDTH)
    audio_ff = index_ffn(reader, args.block, "audio_ff", AUDIO_WIDTH)
    video_table = cpu_values(find_tensor(reader, args.block, "scale_shift_table"))
    audio_table = cpu_values(find_tensor(reader, args.block, "audio_scale_shift_table"))
    if tuple(video_table.shape) != (9, VIDEO_WIDTH):
        raise RuntimeError("unexpected_video_scale_shift_table_shape")
    if tuple(audio_table.shape) != (9, AUDIO_WIDTH):
        raise RuntimeError("unexpected_audio_scale_shift_table_shape")

    video = torch.randn((1, args.tokens, VIDEO_WIDTH), device=device, dtype=dtype)
    audio = torch.randn((1, args.audio_tokens, AUDIO_WIDTH), device=device, dtype=dtype)
    video_timestep = torch.randn(
        (1, args.tokens, 9, VIDEO_WIDTH), device=device, dtype=dtype
    ) * 0.01
    audio_timestep = torch.randn(
        (1, args.audio_tokens, 9, AUDIO_WIDTH), device=device, dtype=dtype
    ) * 0.01

    # Warm both FFN GEMM shapes for both modalities before measuring.
    for x, tensors, width in (
        (video, video_ff, VIDEO_WIDTH),
        (audio, audio_ff, AUDIO_WIDTH),
    ):
        warm_hidden = linear_from_gguf(x, tensors, "net.0.proj", device)
        del warm_hidden
        hidden = torch.randn(
            (1, x.shape[1], FF_MULTIPLIER * width), device=device, dtype=dtype
        )
        warm_output = linear_from_gguf(hidden, tensors, "net.2", device)
        del hidden, warm_output

    del reader
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = snapshot()
    torch.cuda.reset_peak_memory_stats()
    progress("ffn_gemm_warmup_complete",
             baseline_allocated_bytes=baseline["allocated_bytes"])

    # The block's FFN modulation occupies table rows 3:6: shift, scale, gate.
    v_mod = video_table[3:6].to(device=device, dtype=dtype)[None, None] + video_timestep[:, :, 3:6, :]
    v_shift, v_scale, v_gate = v_mod.unbind(dim=2)
    video_scaled = F.rms_norm(video, (VIDEO_WIDTH,), eps=EPS) * (1.0 + v_scale) + v_shift
    del v_mod, v_shift, v_scale, video_timestep
    video_ff_out = run_ffn(video_scaled, video_ff, device)
    video_after = video + video_ff_out * v_gate
    del video_scaled, video_ff_out, v_gate, video, video_ff, video_table
    progress("video_ffn_complete", **snapshot())

    a_mod = audio_table[3:6].to(device=device, dtype=dtype)[None, None] + audio_timestep[:, :, 3:6, :]
    a_shift, a_scale, a_gate = a_mod.unbind(dim=2)
    audio_scaled = F.rms_norm(audio, (AUDIO_WIDTH,), eps=EPS) * (1.0 + a_scale) + a_shift
    del a_mod, a_shift, a_scale, audio_timestep
    audio_ff_out = run_ffn(audio_scaled, audio_ff, device)
    audio_after = audio + audio_ff_out * a_gate
    del audio_scaled, audio_ff_out, a_gate, audio, audio_ff, audio_table

    finite = bool(torch.isfinite(video_after).all().item() and
                  torch.isfinite(audio_after).all().item())
    if not finite:
        raise RuntimeError("non_finite_ffn_output")
    checksum = float(video_after.float().sum().item() + audio_after.float().sum().item())
    shapes = [list(video_after.shape), list(audio_after.shape)]
    del video_after, audio_after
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
        "test": "gguf_video_audio_ffn",
        "real_gguf_weights": True,
        "real_full_transformer_block": False,
        "executed": [
            "video_ffn_adaln_tanh_gelu_gated_residual",
            "audio_ffn_adaln_tanh_gelu_gated_residual",
        ],
        "synthetic_inputs": [
            "video_tokens", "audio_tokens", "video_timestep_modulation",
            "audio_timestep_modulation",
        ],
        "block": args.block,
        "video_tokens": args.tokens,
        "audio_tokens": args.audio_tokens,
        "ffn_multiplier": FF_MULTIPLIER,
        "dtype": str(dtype),
        "output_shapes": shapes,
        "cuda_device": torch.cuda.get_device_name(device),
        "baseline": baseline,
        "after_cleanup": after,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "allocations_released": released,
        "output_finite": finite,
        "checksum": round(checksum, 6),
        "elapsed_seconds": round(time.perf_counter() - args.started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--audio-tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    args.started = time.perf_counter()
    try:
        result = run(args)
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
        print(json.dumps({
            "status": "error",
            "test": "gguf_video_audio_ffn",
            "error_type": type(exc).__name__,
            "error": str(exc)[:200],
        }, separators=(",", ":")))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
