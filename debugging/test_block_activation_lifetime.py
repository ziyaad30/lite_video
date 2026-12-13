"""Synthetic one-block LTX-2.3 activation-lifetime / VRAM diagnostic.

This deliberately does NOT load or execute model weights. It reserves the measured
block-1 FP32 weight footprint by default, then allocates representative video/audio
states and attention/FFN intermediates in the reviewed block execution order.
Use explicit token counts to test other geometries. Results are memory-planning
evidence only, not a numerical transformer-forward validation.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time

import torch


VIDEO_WIDTH = 4096
AUDIO_WIDTH = 2048
VIDEO_HEADS = 32
VIDEO_HEAD_DIM = 128
AUDIO_HEADS = 32
AUDIO_HEAD_DIM = 64
DEFAULT_BLOCK_WEIGHT_BYTES = 1_546_781_440


def emit_progress(stage: str, **values) -> None:
    print(json.dumps({"event": "progress", "stage": stage, **values}, separators=(",", ":")), file=sys.stderr, flush=True)


def cuda_sync() -> None:
    torch.cuda.synchronize()


def memory_snapshot() -> dict:
    cuda_sync()
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
    }


def make_state(tokens: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn((1, tokens, width), device=device, dtype=dtype)


def attention(query_tokens: int, key_tokens: int, heads: int, head_dim: int,
              device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    q = torch.randn((1, heads, query_tokens, head_dim), device=device, dtype=dtype)
    k = torch.randn((1, heads, key_tokens, head_dim), device=device, dtype=dtype)
    v = torch.randn((1, heads, key_tokens, head_dim), device=device, dtype=dtype)
    result = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    return result.transpose(1, 2).contiguous().view(1, query_tokens, heads * head_dim)


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is disabled")
    if args.video_tokens <= 0 or args.audio_tokens <= 0 or args.context_tokens <= 0:
        raise ValueError("all token counts must be positive")
    if args.reserve_block_weight_bytes < 0:
        raise ValueError("reserve_block_weight_bytes cannot be negative")

    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    torch.cuda.empty_cache()
    gc.collect()
    cuda_sync()
    baseline = memory_snapshot()
    emit_progress("cuda_ready", device=str(device), dtype=args.dtype,
                  video_tokens=args.video_tokens, audio_tokens=args.audio_tokens,
                  context_tokens=args.context_tokens)

    weight_reservation = None
    if args.reserve_block_weight_bytes:
        weight_reservation = torch.empty(
            (args.reserve_block_weight_bytes,), device=device, dtype=torch.uint8
        )
    after_weight_reservation = memory_snapshot()

    video = make_state(args.video_tokens, VIDEO_WIDTH, device, dtype)
    audio = make_state(args.audio_tokens, AUDIO_WIDTH, device, dtype)
    video_context = make_state(args.context_tokens, VIDEO_WIDTH, device, dtype)
    audio_context = make_state(args.context_tokens, AUDIO_WIDTH, device, dtype)

    stages = []

    def mark(name: str) -> None:
        snap = memory_snapshot()
        stages.append({"stage": name, **snap})
        emit_progress(name, allocated_bytes=snap["allocated_bytes"],
                      reserved_bytes=snap["reserved_bytes"], free_bytes=snap["free_bytes"])

    torch.cuda.reset_peak_memory_stats()
    mark("persistent_states_ready")

    # 1. Video self-attention and residual.
    attended = attention(args.video_tokens, args.video_tokens, VIDEO_HEADS,
                         VIDEO_HEAD_DIM, device, dtype)
    video = video + attended
    del attended
    mark("video_self_attention_complete")

    # 2. Video text cross-attention and residual.
    attended = attention(args.video_tokens, args.context_tokens, VIDEO_HEADS,
                         VIDEO_HEAD_DIM, device, dtype)
    video = video + attended
    del attended
    mark("video_text_attention_complete")

    # 3. Audio self-attention and residual.
    attended = attention(args.audio_tokens, args.audio_tokens, AUDIO_HEADS,
                         AUDIO_HEAD_DIM, device, dtype)
    audio = audio + attended
    del attended
    mark("audio_self_attention_complete")

    # 4. Audio text cross-attention and residual.
    attended = attention(args.audio_tokens, args.context_tokens, AUDIO_HEADS,
                         AUDIO_HEAD_DIM, device, dtype)
    audio = audio + attended
    del attended
    mark("audio_text_attention_complete")

    # 5. Both pre-AV snapshots must coexist until both directions finish.
    video_pre_av = video.clone()
    audio_pre_av = audio.clone()
    mark("pre_av_snapshots_ready")

    # 6. A2V: video queries attend to audio snapshot; output width is video width.
    # The A2V projection uses audio-sized inner attention (32 x 64).
    attended = attention(args.video_tokens, args.audio_tokens, AUDIO_HEADS,
                         AUDIO_HEAD_DIM, device, dtype)
    a2v_update = torch.nn.functional.pad(
        attended, (0, VIDEO_WIDTH - AUDIO_WIDTH)
    )
    video = video + a2v_update
    del attended, a2v_update
    mark("audio_to_video_complete")

    # 7. V2A: audio queries attend to the unchanged video pre-AV snapshot.
    # Its inner attention width is video-sized (32 x 128).
    attended = attention(args.audio_tokens, args.video_tokens, VIDEO_HEADS,
                         VIDEO_HEAD_DIM, device, dtype)
    v2a_update = attended[..., :AUDIO_WIDTH]
    audio = audio + v2a_update
    del attended, v2a_update
    del video_pre_av, audio_pre_av
    mark("video_to_audio_and_snapshot_release_complete")

    # 8. Video FFN expansion (4x width) and residual.
    video_ff = torch.randn((1, args.video_tokens, VIDEO_WIDTH * 4),
                           device=device, dtype=dtype)
    video = video + torch.zeros_like(video)
    del video_ff
    mark("video_ffn_expansion_released")

    # 9. Audio FFN expansion (4x width) and residual.
    audio_ff = torch.randn((1, args.audio_tokens, AUDIO_WIDTH * 4),
                           device=device, dtype=dtype)
    audio = audio + torch.zeros_like(audio)
    del audio_ff
    mark("audio_ffn_expansion_released")

    del video, audio, video_context, audio_context, weight_reservation
    gc.collect()
    torch.cuda.empty_cache()
    cuda_sync()
    after_cleanup = memory_snapshot()
    peak_allocated = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())

    return {
        "status": "ok",
        "test": "synthetic_block_activation_lifetime",
        "is_real_model_forward": False,
        "device": str(device),
        "dtype": args.dtype,
        "geometry": {
            "video_tokens": args.video_tokens,
            "audio_tokens": args.audio_tokens,
            "context_tokens": args.context_tokens,
            "video_width": VIDEO_WIDTH,
            "audio_width": AUDIO_WIDTH,
            "heads": 32,
            "video_head_dim": VIDEO_HEAD_DIM,
            "audio_head_dim": AUDIO_HEAD_DIM,
        },
        "reserved_block_weight_bytes": args.reserve_block_weight_bytes,
        "baseline": baseline,
        "after_weight_reservation": after_weight_reservation,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "min_free_bytes_during_test": min([s["free_bytes"] for s in stages], default=after_weight_reservation["free_bytes"]),
        "stages": stages,
        "after_cleanup": after_cleanup,
        "activation_allocations_released": after_cleanup["allocated_bytes"] <= baseline["allocated_bytes"] + args.cleanup_tolerance_bytes,
        "elapsed_seconds": round(time.perf_counter() - args.started_at, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-tokens", type=int, default=256)
    parser.add_argument("--audio-tokens", type=int, default=128)
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--reserve-block-weight-bytes", type=int, default=DEFAULT_BLOCK_WEIGHT_BYTES)
    parser.add_argument("--cleanup-tolerance-bytes", type=int, default=16 * 1024 * 1024)
    args = parser.parse_args()
    args.started_at = time.perf_counter()
    try:
        result = run(args)
    except Exception as exc:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        result = {"status": "error", "test": "synthetic_block_activation_lifetime",
                  "error_type": type(exc).__name__, "error": str(exc)[:240]}
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
