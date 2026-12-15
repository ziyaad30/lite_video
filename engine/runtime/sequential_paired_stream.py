#!/usr/bin/env python
"""Execute a synthetic-input paired-stream forward through selected real GGUF blocks.

GGUF payloads remain CPU/mmap-backed. Each linear operation dequantizes and
stages only its current matrix; video/audio activations and prompt contexts
persist across block boundaries. This is a transformer-block streaming
diagnostic, not production conditioning or generation.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from gguf import GGUFReader

from engine.runtime.video_attn1 import (
    DEFAULT_GGUF, cpu_values, index_block, linear_from_gguf, snapshot,
)
from engine.runtime.video_block_prefix import (
    attention as video_attention, find_block_parameter,
)
from engine.runtime.audio_block_prefix import (
    WIDTH as AUDIO_WIDTH, attention as audio_attention,
    audio_position_bounds, audio_split_rope,
)
from engine.runtime.bidirectional_av_cross_attention import (
    cross_attention, temporal_bounds, av_modulation,
)
from engine.runtime.video_audio_ffn import index_ffn, run_ffn
from engine.runtime.ltx_video_rope import make_video_patch_position_grid

VIDEO_WIDTH = 4096
EPS = 1e-6
ALL_BLOCKS = tuple(range(48))


def emit(event: str, **values) -> None:
    print(json.dumps({"event": event, **values}, separators=(",", ":")),
          file=sys.stderr, flush=True)


def finite(*values: torch.Tensor) -> bool:
    return all(bool(torch.isfinite(value).all().item()) for value in values)


def ram_snapshot() -> dict:
    try:
        import psutil
        process = psutil.Process()
        return {
            "process_rss_bytes": int(process.memory_info().rss),
            "system_available_bytes": int(psutil.virtual_memory().available),
        }
    except Exception:
        return {"process_rss_bytes": None, "system_available_bytes": None}


def trim_working_set() -> bool:
    if os.name != "nt":
        return False
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL
    if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    return True


def block_tensors(reader, block: int):
    modules = {}
    for key, module in (
        ("v_sa", "attn1"), ("v_ca", "attn2"),
        ("a_sa", "audio_attn1"), ("a_ca", "audio_attn2"),
        ("a2v", "audio_to_video_attn"), ("v2a", "video_to_audio_attn"),
    ):
        found = index_block(reader, block, module)
        found.pop("_has_gate")
        modules[key] = found
    modules["v_ff"] = index_ffn(reader, block, "ff", VIDEO_WIDTH)
    modules["a_ff"] = index_ffn(reader, block, "audio_ff", AUDIO_WIDTH)

    tables = {
        "v": cpu_values(find_block_parameter(reader, block, "scale_shift_table")),
        "a": cpu_values(find_block_parameter(reader, block, "audio_scale_shift_table")),
        "vp": cpu_values(find_block_parameter(reader, block, "prompt_scale_shift_table")),
        "ap": cpu_values(find_block_parameter(reader, block, "audio_prompt_scale_shift_table")),
        "vav": cpu_values(find_block_parameter(reader, block, "scale_shift_table_a2v_ca_video")),
        "aav": cpu_values(find_block_parameter(reader, block, "scale_shift_table_a2v_ca_audio")),
    }
    expected = {
        "v": (9, VIDEO_WIDTH), "a": (9, AUDIO_WIDTH),
        "vp": (2, VIDEO_WIDTH), "ap": (2, AUDIO_WIDTH),
        "vav": (5, VIDEO_WIDTH), "aav": (5, AUDIO_WIDTH),
    }
    for key, shape in expected.items():
        if tuple(tables[key].shape) != shape:
            raise RuntimeError(f"block_table_shape_mismatch:{block}:{key}")
    max_matrix_bytes = max(
        int(tensor.n_elements) * 2
        for group in modules.values()
        for name, tensor in group.items()
        if name.endswith(".weight")
    )
    return modules, tables, max_matrix_bytes


def warm_first_block(reader, video, audio, device):
    modules, tables, _ = block_tensors(reader, 0)
    for x, key in (
        (video, "v_sa"), (video, "v_ca"), (audio, "a_sa"),
        (audio, "a_ca"), (video, "a2v"), (audio, "v2a"),
    ):
        warm = linear_from_gguf(x, modules[key], "to_q", device)
        del warm
    for x, key, width in (
        (video, "v_ff", VIDEO_WIDTH), (audio, "a_ff", AUDIO_WIDTH),
    ):
        hidden = linear_from_gguf(x, modules[key], "net.0.proj", device)
        del hidden
        hidden = torch.empty((1, x.shape[1], 4 * width), device=device, dtype=x.dtype)
        output = linear_from_gguf(hidden, modules[key], "net.2", device)
        del hidden, output
    del modules, tables
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


@torch.inference_mode()
def execute_block(reader, block, video, audio, v_context, a_context,
                  v_t, a_t, v_av_scale_t, a_av_scale_t,
                  v_av_gate_t, a_av_gate_t, v_grid, a_rope, v_av_rope,
                  device, dtype, safety_bytes, v_prompt_t=None, a_prompt_t=None):
    modules, tables, max_matrix_bytes = block_tensors(reader, block)
    free_now, _ = torch.cuda.mem_get_info()
    if max_matrix_bytes + safety_bytes > free_now:
        raise RuntimeError(f"vram_safety_guard:block={block}:need={max_matrix_bytes + safety_bytes}:free={free_now}")

    v_table, a_table = tables["v"], tables["a"]
    v_prompt, a_prompt = tables["vp"], tables["ap"]
    v_av_table, a_av_table = tables["vav"], tables["aav"]
    v_sa, v_ca = modules["v_sa"], modules["v_ca"]
    a_sa, a_ca = modules["a_sa"], modules["a_ca"]
    a2v, v2a = modules["a2v"], modules["v2a"]
    v_ff, a_ff = modules["v_ff"], modules["a_ff"]
    video_tokens, audio_tokens = video.shape[1], audio.shape[1]
    context_tokens = v_context.shape[1]

    # Video self-attention.
    mod = v_table[:3].to(device=device, dtype=dtype)[None, None] + v_t[:, :, :3]
    shift, scale, gate = mod.unbind(dim=2)
    qin = F.rms_norm(video, (VIDEO_WIDTH,), eps=EPS) * (1 + scale) + shift
    del mod, shift, scale
    out = video_attention(
        qin, qin, v_sa, tokens=video_tokens, context_tokens=video_tokens,
        device=device, rope_grid=v_grid,
        rope_config={"theta": 10000.0, "max_positions": (20.0, 2048.0, 2048.0)},
    )
    video = video + out * gate
    del qin, out, gate
    if not finite(video):
        raise RuntimeError(f"non_finite:block={block}:video_self_attention")

    # Video text cross-attention.
    mod = v_table[6:9].to(device=device, dtype=dtype)[None, None] + v_t[:, :, 6:9]
    shift, scale, gate = mod.unbind(dim=2)
    qin = F.rms_norm(video, (VIDEO_WIDTH,), eps=EPS) * (1 + scale) + shift
    del mod, shift, scale
    prompt = v_prompt.to(device=device, dtype=dtype)[None, None]
    if v_prompt_t is not None:
        prompt = prompt + v_prompt_t
    pshift, pscale = prompt.unbind(dim=2)
    context = v_context * (1 + pscale) + pshift
    del prompt, pshift, pscale
    out = video_attention(
        qin, context, v_ca, tokens=video_tokens,
        context_tokens=context_tokens, device=device,
    )
    video = video + out * gate
    del qin, context, out, gate
    if not finite(video):
        raise RuntimeError(f"non_finite:block={block}:video_text_attention")

    # Audio self-attention.
    mod = a_table[:3].to(device=device, dtype=dtype)[None, None] + a_t[:, :, :3]
    shift, scale, gate = mod.unbind(dim=2)
    qin = F.rms_norm(audio, (AUDIO_WIDTH,), eps=EPS) * (1 + scale) + shift
    del mod, shift, scale
    out = audio_attention(
        qin, qin, a_sa, tokens=audio_tokens, context_tokens=audio_tokens,
        device=device, rope_frequencies=a_rope,
    )
    audio = audio + out * gate
    del qin, out, gate
    if not finite(audio):
        raise RuntimeError(f"non_finite:block={block}:audio_self_attention")

    # Audio text cross-attention.
    mod = a_table[6:9].to(device=device, dtype=dtype)[None, None] + a_t[:, :, 6:9]
    shift, scale, gate = mod.unbind(dim=2)
    qin = F.rms_norm(audio, (AUDIO_WIDTH,), eps=EPS) * (1 + scale) + shift
    del mod, shift, scale
    prompt = a_prompt.to(device=device, dtype=dtype)[None, None]
    if a_prompt_t is not None:
        prompt = prompt + a_prompt_t
    pshift, pscale = prompt.unbind(dim=2)
    context = a_context * (1 + pscale) + pshift
    del prompt, pshift, pscale
    out = audio_attention(
        qin, context, a_ca, tokens=audio_tokens,
        context_tokens=context_tokens, device=device,
    )
    audio = audio + out * gate
    del qin, context, out, gate
    if not finite(audio):
        raise RuntimeError(f"non_finite:block={block}:audio_text_attention")

    # Bidirectional AV attention from the same pre-cross snapshots.
    video_pre, audio_pre = video, audio
    v_scale, v_shift, a2v_gate = av_modulation(
        v_av_table, v_av_scale_t, v_av_gate_t, slice(0, 2), device, dtype)
    a_scale, a_shift, _ = av_modulation(
        a_av_table, a_av_scale_t, a_av_gate_t, slice(0, 2), device, dtype)
    qin = F.rms_norm(video_pre, (VIDEO_WIDTH,), eps=EPS) * (1 + v_scale) + v_shift
    kv = F.rms_norm(audio_pre, (AUDIO_WIDTH,), eps=EPS) * (1 + a_scale) + a_shift
    del v_scale, v_shift, a_scale, a_shift
    out = cross_attention(qin, kv, a2v, v_av_rope, a_rope, device)
    video_after = video_pre + out * a2v_gate
    del qin, kv, out, a2v_gate

    a_scale, a_shift, v2a_gate = av_modulation(
        a_av_table, a_av_scale_t, a_av_gate_t, slice(2, 4), device, dtype)
    v_scale, v_shift, _ = av_modulation(
        v_av_table, v_av_scale_t, v_av_gate_t, slice(2, 4), device, dtype)
    qin = F.rms_norm(audio_pre, (AUDIO_WIDTH,), eps=EPS) * (1 + a_scale) + a_shift
    kv = F.rms_norm(video_pre, (VIDEO_WIDTH,), eps=EPS) * (1 + v_scale) + v_shift
    del a_scale, a_shift, v_scale, v_shift
    out = cross_attention(qin, kv, v2a, a_rope, v_av_rope, device)
    audio_after = audio_pre + out * v2a_gate
    del qin, kv, out, v2a_gate, video_pre, audio_pre
    video, audio = video_after, audio_after
    del video_after, audio_after
    if not finite(video, audio):
        raise RuntimeError(f"non_finite:block={block}:bidirectional_av")

    # Video FFN.
    mod = v_table[3:6].to(device=device, dtype=dtype)[None, None] + v_t[:, :, 3:6]
    shift, scale, gate = mod.unbind(dim=2)
    scaled = F.rms_norm(video, (VIDEO_WIDTH,), eps=EPS) * (1 + scale) + shift
    del mod, shift, scale
    out = run_ffn(scaled, v_ff, device)
    video_next = video + out * gate
    del scaled, out, gate, video

    # Audio FFN.
    mod = a_table[3:6].to(device=device, dtype=dtype)[None, None] + a_t[:, :, 3:6]
    shift, scale, gate = mod.unbind(dim=2)
    scaled = F.rms_norm(audio, (AUDIO_WIDTH,), eps=EPS) * (1 + scale) + shift
    del mod, shift, scale
    out = run_ffn(scaled, a_ff, device)
    audio_next = audio + out * gate
    del scaled, out, gate, audio

    if not finite(video_next, audio_next):
        raise RuntimeError(f"non_finite:block={block}:ffn")
    del modules, tables, v_table, a_table, v_prompt, a_prompt
    del v_av_table, a_av_table, v_sa, v_ca, a_sa, a_ca, a2v, v2a, v_ff, a_ff
    return video_next, audio_next, max_matrix_bytes


def build_real_timestep_modulations(reader, device, dtype):
    """Run the eight checkpoint AdaLN MLPs once and share their outputs across blocks."""
    from engine.runtime.adaln_timestep import read_config, index_tensors, run_adaln
    from engine.runtime.adaln_timestep import VIDEO_TIMESTEP, AUDIO_TIMESTEP, VIDEO_SIGMA, AUDIO_SIGMA
    config = read_config(reader)
    if not bool(config.get("cross_attention_adaln", False)): raise RuntimeError("checkpoint_cross_attention_adaln_disabled")
    if not bool(config.get("use_prompt_adaln_single", True)): raise RuntimeError("prompt_adaln_disabled")
    tscale = float(config.get("timestep_scale_multiplier", 1000.0))
    avscale = float(config.get("av_ca_timestep_scale_multiplier", 1.0))
    if tscale == 0 or not torch.isfinite(torch.tensor([tscale, avscale])).all(): raise RuntimeError("invalid_timestep_scale_config")
    av_factor = avscale / tscale
    tensors = index_tensors(reader)
    specs = (("video_main", "adaln_single", 4096, 9, VIDEO_TIMESTEP * tscale),
             ("audio_main", "audio_adaln_single", 2048, 9, AUDIO_TIMESTEP * tscale),
             ("video_prompt", "prompt_adaln_single", 4096, 2, VIDEO_SIGMA * tscale),
             ("audio_prompt", "audio_prompt_adaln_single", 2048, 2, AUDIO_SIGMA * tscale),
             ("video_av", "av_ca_video_scale_shift_adaln_single", 4096, 4, VIDEO_TIMESTEP * tscale),
             ("audio_av", "av_ca_audio_scale_shift_adaln_single", 2048, 4, AUDIO_TIMESTEP * tscale),
             ("a2v_gate", "av_ca_a2v_gate_adaln_single", 4096, 1, AUDIO_SIGMA * tscale * av_factor),
             ("v2a_gate", "av_ca_v2a_gate_adaln_single", 2048, 1, VIDEO_SIGMA * tscale * av_factor))
    outputs = {}
    for label, prefix, width, coefficient, timestep in specs:
        value = run_adaln(tensors, prefix, width, coefficient, timestep)
        outputs[label] = value.to(device=device, dtype=dtype)
        del value
        torch.cuda.synchronize()
        gc.collect()
    result = {"video_t": outputs["video_main"], "audio_t": outputs["audio_main"],
              "video_prompt_t": outputs["video_prompt"], "audio_prompt_t": outputs["audio_prompt"],
              "video_av_scale_t": outputs["video_av"].reshape(1, 1, 4 * 4096),
              "audio_av_scale_t": outputs["audio_av"].reshape(1, 1, 4 * 2048),
              "video_av_gate_t": outputs["a2v_gate"].reshape(1, 1, 4096), "audio_av_gate_t": outputs["v2a_gate"].reshape(1, 1, 2048)}
    if not all(bool(torch.isfinite(v).all().item()) for v in result.values()): raise RuntimeError("non_finite_real_timestep_modulation")
    return result, {"real_gguf_adaln": True, "timestep_scale_multiplier": tscale,
                    "av_ca_timestep_scale_multiplier": avscale, "prompt_adaln": True,
                    "cross_attention_adaln": True, "outputs_finite": True}

def parse_blocks(value: str) -> tuple[int, ...]:
    normalized = value.strip().lower()
    if normalized == "all":
        return tuple(range(48))
    try:
        blocks = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError("blocks_must_be_all_or_comma_separated_indices") from exc
    if not blocks or len(set(blocks)) != len(blocks) or any(b < 0 or b >= 48 for b in blocks):
        raise ValueError("invalid_block_list")
    return blocks


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    if min(args.video_tokens, args.audio_tokens, args.context_tokens,
           args.frames, args.latent_height, args.latent_width,
           args.temporal_scale, args.spatial_scale, args.trim_block) <= 0 or args.fps <= 0:
        raise ValueError("positive_geometry_scales_fps_and_trim_required")
    if args.frames * args.latent_height * args.latent_width != args.video_tokens:
        raise ValueError("video_tokens_must_match_patch_geometry")
    blocks = parse_blocks(args.blocks)
    path = Path(args.gguf)
    if not path.is_file():
        raise FileNotFoundError(str(path))

    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    torch.manual_seed(args.seed)
    gc.collect()
    torch.cuda.empty_cache()
    reader = GGUFReader(str(path), "r")

    warm_video = torch.zeros((1, args.video_tokens, VIDEO_WIDTH), device=device, dtype=dtype)
    warm_audio = torch.zeros((1, args.audio_tokens, AUDIO_WIDTH), device=device, dtype=dtype)
    warm_first_block(reader, warm_video, warm_audio, device)
    del warm_video, warm_audio
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    cold_baseline = snapshot()

    conditioning_info = None
    if args.real_conditioning:
        from management.settings import GEMMA_GGUF, CONNECTOR_PROJECTION
        from conditioning.conditioning_v23 import encode_prompt_v23

        encoded = encode_prompt_v23(
            args.prompt, str(args.gemma or GEMMA_GGUF),
            str(args.projection or CONNECTOR_PROJECTION), str(path),
            gpu_layers=args.gpu_layers, gguf_reader=reader,
        )
        if not isinstance(encoded, list) or len(encoded) != 1 or len(encoded[0]) != 2:
            raise RuntimeError("real_conditioning_container_invalid")
        combined, metadata = encoded[0]
        mask = metadata.get("attention_mask")
        if (combined.ndim != 3 or combined.shape[0] != 1
                or combined.shape[-1] != VIDEO_WIDTH + AUDIO_WIDTH
                or combined.device.type != "cuda"
                or mask is None or tuple(mask.shape) != tuple(combined.shape[:2])
                or mask.dtype != torch.bool or not bool(mask.all().item())
                or not bool(torch.isfinite(combined).all().item())):
            raise RuntimeError("real_conditioning_context_or_mask_invalid")
        args.context_tokens = int(combined.shape[1])
        # Split the concatenated feature dimension, preserving the shared
        # 1,024-token sequence; cast each stream to transformer activation dtype.
        v_context = combined[..., :VIDEO_WIDTH].to(dtype=dtype)
        a_context = combined[..., VIDEO_WIDTH:].to(dtype=dtype)
        conditioning_info = {
            "real_gemma_capture": True,
            "real_aggregate_projection": True,
            "real_connector_weights": True,
            "context_tokens": args.context_tokens,
            "video_context_shape": list(v_context.shape),
            "audio_context_shape": list(a_context.shape),
            "attention_mask_all_valid": True,
        }
        del encoded, combined, metadata, mask
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    else:
        v_context = torch.randn((1, args.context_tokens, VIDEO_WIDTH), device=device, dtype=dtype)
        a_context = torch.randn((1, args.context_tokens, AUDIO_WIDTH), device=device, dtype=dtype)

    video = torch.randn((1, args.video_tokens, VIDEO_WIDTH), device=device, dtype=dtype)
    audio = torch.randn((1, args.audio_tokens, AUDIO_WIDTH), device=device, dtype=dtype)
    timestep_modulation_info = None
    timestep_values = None
    if args.real_timestep_modulation:
        timestep_values, timestep_modulation_info = build_real_timestep_modulations(reader, device, dtype)
        v_t, a_t = timestep_values["video_t"], timestep_values["audio_t"]
        v_prompt_t, a_prompt_t = timestep_values["video_prompt_t"], timestep_values["audio_prompt_t"]
        v_av_scale_t, a_av_scale_t = timestep_values["video_av_scale_t"], timestep_values["audio_av_scale_t"]
        v_av_gate_t, a_av_gate_t = timestep_values["video_av_gate_t"], timestep_values["audio_av_gate_t"]
    else:
        v_t = torch.randn((1, 1, 9, VIDEO_WIDTH), device=device, dtype=dtype) * 0.01
        a_t = torch.randn((1, 1, 9, AUDIO_WIDTH), device=device, dtype=dtype) * 0.01
        v_prompt_t = a_prompt_t = None
        v_av_scale_t = torch.zeros((1, 1, 4 * VIDEO_WIDTH), device=device, dtype=dtype)
        a_av_scale_t = torch.zeros((1, 1, 4 * AUDIO_WIDTH), device=device, dtype=dtype)
        v_av_gate_t = torch.zeros((1, 1, VIDEO_WIDTH), device=device, dtype=dtype)
        a_av_gate_t = torch.zeros((1, 1, AUDIO_WIDTH), device=device, dtype=dtype)

    v_grid = make_video_patch_position_grid(
        args.frames, args.latent_height, args.latent_width, fps=args.fps,
        device=device, scale_factors=(args.temporal_scale, args.spatial_scale,
                                      args.spatial_scale), causal_fix=True)
    a_bounds = audio_position_bounds(args.audio_tokens, device)
    a_rope = audio_split_rope(a_bounds, dtype)
    v_bounds = temporal_bounds(args.frames, device, args.fps).repeat_interleave(
        args.latent_height * args.latent_width, dim=2)
    v_av_rope = audio_split_rope(v_bounds, dtype)

    torch.cuda.synchronize()
    baseline = snapshot()
    torch.cuda.reset_peak_memory_stats()
    emit("stream_warmup_complete", baseline_allocated_bytes=baseline["allocated_bytes"],
         baseline_reserved_bytes=baseline["reserved_bytes"], block_count=len(blocks))

    safety_bytes = args.safety_free_mib * 1024 * 1024
    max_peak_allocated = 0
    max_peak_reserved = 0
    min_free_bytes = int(torch.cuda.mem_get_info()[0])
    max_matrix_bytes = 0
    max_process_rss = 0
    min_system_available = None
    completed = []
    trim_events = 0
    started = args.started

    for position, block in enumerate(blocks, 1):
        video, audio, matrix_bytes = execute_block(
            reader, block, video, audio, v_context, a_context, v_t, a_t,
            v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t,
            v_grid, a_rope, v_av_rope, device, dtype, safety_bytes,
            v_prompt_t=v_prompt_t, a_prompt_t=a_prompt_t,
        )
        torch.cuda.synchronize()
        peak_alloc = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        max_peak_allocated = max(max_peak_allocated, peak_alloc)
        max_peak_reserved = max(max_peak_reserved, peak_reserved)
        max_matrix_bytes = max(max_matrix_bytes, matrix_bytes)
        free_bytes = int(torch.cuda.mem_get_info()[0])
        min_free_bytes = min(min_free_bytes, free_bytes)

        # execute_block's local references have expired; only persistent
        # activations/contexts/conditioning should remain allocated.
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        after = snapshot()
        if after["allocated_bytes"] > baseline["allocated_bytes"] + 4 * 1024 * 1024:
            raise RuntimeError(
                f"block_gpu_release_failed:{block}:"
                f"{after['allocated_bytes']}:{baseline['allocated_bytes']}"
            )
        if not finite(video, audio):
            raise RuntimeError(f"non_finite_stream_after_block:{block}")
        completed.append(block)

        trimmed = False
        if position % args.trim_block == 0 or position == len(blocks):
            trimmed = trim_working_set()
            if trimmed:
                trim_events += 1
        ram = ram_snapshot()
        if ram["process_rss_bytes"] is not None:
            max_process_rss = max(max_process_rss, ram["process_rss_bytes"])
        if ram["system_available_bytes"] is not None:
            min_system_available = (ram["system_available_bytes"] if min_system_available is None
                                    else min(min_system_available, ram["system_available_bytes"]))
        emit(
            "block_complete", completed=position, total=len(blocks), block=block,
            allocated_bytes=after["allocated_bytes"],
            reserved_bytes=after["reserved_bytes"], free_bytes=after["free_bytes"],
            max_peak_allocated_bytes=max_peak_allocated,
            process_rss_bytes=ram["process_rss_bytes"],
            system_available_bytes=ram["system_available_bytes"],
            working_set_trimmed=trimmed,
            elapsed_seconds=round(time.perf_counter() - started, 3),
        )
        torch.cuda.reset_peak_memory_stats()

    output_finite = finite(video, audio)
    checksum = float(video.float().sum().item() + audio.float().sum().item())
    output_shapes = [list(video.shape), list(audio.shape)]
    del video, audio, v_context, a_context, v_t, a_t
    del v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t
    if args.real_timestep_modulation:
        del v_prompt_t, a_prompt_t, timestep_values
    del v_grid, a_bounds, a_rope, v_bounds, v_av_rope, reader
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after_cleanup = snapshot()
    cleanup_released = after_cleanup["allocated_bytes"] <= cold_baseline["allocated_bytes"] + 2 * 1024 * 1024
    return {
        "status": "ok" if output_finite and cleanup_released else "error",
        "test": "gguf_sequential_paired_stream",
        "real_gguf_weights": True,
        "real_full_transformer_blocks": len(completed),
        "production_conditioning": bool(args.real_conditioning),
        "conditioning": conditioning_info,
        "real_timestep_modulation": timestep_modulation_info,
        "synthetic_inputs": [
            "initial_video_tokens", "initial_audio_tokens",
            *( [] if args.real_conditioning else ["video_text_context", "audio_text_context"] ),
            "video_timestep_modulation", "audio_timestep_modulation",
            "av_timestep_modulation",
        ],
        "blocks_completed": completed,
        "output_shapes": output_shapes,
        "dtype": str(dtype),
        "cuda_device": torch.cuda.get_device_name(device),
        "cold_baseline_allocated_bytes": cold_baseline["allocated_bytes"],
        "baseline_allocated_bytes": baseline["allocated_bytes"],
        "baseline_reserved_bytes": baseline["reserved_bytes"],
        "peak_allocated_bytes": max_peak_allocated,
        "peak_reserved_bytes": max_peak_reserved,
        "max_single_matrix_gpu_bytes": max_matrix_bytes,
        "min_free_bytes": min_free_bytes,
        "max_process_rss_bytes": max_process_rss or None,
        "min_system_available_bytes": min_system_available,
        "after_final_cleanup": after_cleanup,
        "block_gpu_weights_released_each_boundary": True,
        "final_cleanup_released": cleanup_released,
        "working_set_trim_interval": args.trim_block,
        "working_set_trim_events": trim_events,
        "working_set_trim_supported": os.name == "nt",
        "output_finite": output_finite,
        "checksum": round(checksum, 6),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--blocks", default=None)
    parser.add_argument("--real-conditioning", action="store_true",
                        help="Use real Gemma/projection/connector text contexts.")
    parser.add_argument("--real-timestep-modulation", action="store_true",
                        help="Use all eight real Sulphur GGUF timestep/AdaLN modules.")
    parser.add_argument("--prompt", default="A small red fox walks through a snowy forest at sunrise.")
    parser.add_argument("--gemma", default=None)
    parser.add_argument("--projection", default=None)
    parser.add_argument("--gpu-layers", type=int, default=15)
    parser.add_argument("--video-tokens", type=int, default=8)
    parser.add_argument("--audio-tokens", type=int, default=8)
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--latent-height", type=int, default=2)
    parser.add_argument("--latent-width", type=int, default=2)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--temporal-scale", type=int, default=8)
    parser.add_argument("--spatial-scale", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--safety-free-mib", type=int, default=512)
    parser.add_argument("--trim-block", type=int, default=7)
    args = parser.parse_args()
    if args.blocks is None:
        args.blocks = "0,1,24,47" if args.real_conditioning else ",".join(str(i) for i in ALL_BLOCKS)
    started = time.perf_counter()
    args.started = started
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
            "test": "gguf_sequential_paired_stream",
            "error_type": type(exc).__name__,
            "error": str(exc)[:220],
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }, separators=(",", ":")))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
