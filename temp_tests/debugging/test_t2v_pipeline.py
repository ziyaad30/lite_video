# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
"""Isolated latent-tail continuation test using the reusable T2VPipeline API."""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig
from pipelines.runtime.generation import decode_latents


PROMPT = "A small red fox walks through a snowy forest at sunrise."
FPS = 24.0
WIDTH = 512
HEIGHT = 288
INITIAL_FRAMES = 121  # 5 seconds at 24 FPS, valid causal-VAE geometry.
CONTINUATION_FRAMES = 113  # 2-second context + 3-second new section.
VIDEO_CONTEXT_SECONDS = 2.0
INITIAL_OUTPUT = Path("outputs/generated/latent_extend_initial_5s.mp4")
FINAL_OUTPUT = Path("outputs/generated/latent_extend_result.mp4")
CONTINUATION_ONLY_OUTPUT = Path("outputs/generated/latent_extend_continuation_only.mp4")


def report_progress(event, started, label):
    elapsed = time.perf_counter() - started
    if event.get("event") == "stage":
        print(f"\\n[{label}] {event.get('stage', 'working')} ({elapsed:.1f}s)", flush=True)
    elif event.get("event") == "block_progress":
        completed = event.get("completed_pairs", 0)
        total = max(1, event.get("total_pairs", 1))
        percent = 100.0 * completed / total
        print(
            f"\\r[{label}] Sampling {percent:5.1f}% | "
            f"step {event.get('step', '?')}/{event.get('steps', '?')} | "
            f"block {event.get('last_block', '?')} | "
            f"{completed}/{total} pairs | {elapsed:.1f}s",
            end="", flush=True,
        )


def latent_stats(tensor):
    values = tensor.detach().float()
    return {
        "shape": list(values.shape),
        "finite": bool(torch.isfinite(values).all().item()),
        "min": round(float(values.min().item()), 6),
        "max": round(float(values.max().item()), 6),
        "mean": round(float(values.mean().item()), 6),
        "std": round(float(values.std(unbiased=False).item()), 6),
    }


def require_ok(result, stage):
    if result.get("status") != "ok":
        raise RuntimeError(f"{stage}_failed: {result.get('error', result.get('status'))}")


def main():
    parser = argparse.ArgumentParser(description="Test reusable T2V latent-tail continuation.")
    parser.add_argument("--prompt", default=PROMPT, help="Prompt used for both initial generation and continuation.")
    args = parser.parse_args()
    prompt = args.prompt

    started = time.perf_counter()
    config = T2VPipelineConfig(
        width=WIDTH, height=HEIGHT, num_frames=INITIAL_FRAMES,
        frame_rate=FPS, num_inference_steps=2,
    )
    pipe = T2VPipeline(config)

    print("[extend] Stage 1/2: generate initial 5-second clip and retain final latents.", flush=True)
    initial = pipe(
        prompt,
        output_path=INITIAL_OUTPUT,
        output_type="path",
        return_latents=True,
        progress_callback=lambda event: report_progress(event, started, "initial"),
    )
    require_ok(initial, "initial_generation")
    initial_video = initial["latents"]["video"]
    initial_audio = initial["latents"]["audio"]
    if not torch.isfinite(initial_video).all() or not torch.isfinite(initial_audio).all():
        raise RuntimeError("initial_latents_non_finite")

    video_context_count = round(VIDEO_CONTEXT_SECONDS * FPS / 8.0)
    audio_rate = initial_audio.shape[2] / (INITIAL_FRAMES / FPS)
    audio_context_count = round(VIDEO_CONTEXT_SECONDS * audio_rate)
    continuation_video_count = (CONTINUATION_FRAMES + 7) // 8
    video_new_count = continuation_video_count - video_context_count
    audio_new_count = round(video_new_count * 8.0 / FPS * audio_rate)
    continuation_audio_count = audio_context_count + audio_new_count

    if min(video_context_count, audio_context_count, video_new_count, audio_new_count) <= 0:
        raise RuntimeError("invalid_context_or_continuation_latent_count")

    video_context = initial_video[:, :, -video_context_count:, :, :].contiguous()
    audio_context = initial_audio[:, :, -audio_context_count:, :].contiguous()
    video_start_index = initial_video.shape[2] - video_context_count
    audio_start_index = initial_audio.shape[2] - audio_context_count

    print(
        f"\\n[extend] Stage 2/2: continue from {video_context_count} video "
        f"and {audio_context_count} audio context latents; "
        f"generate {video_new_count} video and {audio_new_count} audio latents.",
        flush=True,
    )
    continuation = pipe(
        prompt,
        width=WIDTH,
        height=HEIGHT,
        num_frames=CONTINUATION_FRAMES,
        frame_rate=FPS,
        num_inference_steps=2,
        seed=config.seed + 1,
        output_type="pt",
        return_latents=True,
        decode_output=False,
        video_context_latents=video_context,
        audio_context_latents=audio_context,
        video_position_start_index=video_start_index,
        audio_position_start_index=audio_start_index,
        audio_latent_count=continuation_audio_count,
        progress_callback=lambda event: report_progress(event, started, "continue"),
    )
    require_ok(continuation, "continuation_generation")
    continued_video = continuation["latents"]["video"]
    continued_audio = continuation["latents"]["audio"]

    video_prefix_error = float(
        (continued_video[:, :, :video_context_count] - video_context).abs().max().item()
    )
    audio_prefix_error = float(
        (continued_audio[:, :, :audio_context_count] - audio_context).abs().max().item()
    )
    if video_prefix_error > 0.002 or audio_prefix_error > 0.002:
        raise RuntimeError(
            f"context_latents_not_preserved:video={video_prefix_error:.6g},audio={audio_prefix_error:.6g}"
        )

    merged_video = torch.cat(
        (initial_video, continued_video[:, :, video_context_count:, :, :]), dim=2
    ).contiguous()
    merged_audio = torch.cat(
        (initial_audio, continued_audio[:, :, audio_context_count:, :]), dim=2
    ).contiguous()
    merged_frames = merged_video.shape[2] * 8 - 7
    if not torch.isfinite(merged_video).all() or not torch.isfinite(merged_audio).all():
        raise RuntimeError("merged_latents_non_finite")

    print(
        f"\\n[extend] Decoding continuation-only timeline for comparison.",
        flush=True,
    )
    continuation_only_decoded = decode_latents(
        continued_video,
        continued_audio,
        CONTINUATION_ONLY_OUTPUT,
        video_vae_path=config.video_vae,
        audio_vae_path=config.audio_vae,
        frames_count=CONTINUATION_FRAMES,
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
    )

    print(
        f"\\n[extend] Decoding merged latent timeline: "
        f"{merged_video.shape[2]} video / {merged_audio.shape[2]} audio latents.",
        flush=True,
    )
    decoded = decode_latents(
        merged_video,
        merged_audio,
        FINAL_OUTPUT,
        video_vae_path=config.video_vae,
        audio_vae_path=config.audio_vae,
        frames_count=merged_frames,
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
    )
    print(json.dumps({
        "status": "ok",
        "test": "reusable_t2v_latent_tail_extension",
        "initial_latents": {
            "video": list(initial_video.shape),
            "audio": list(initial_audio.shape),
        },
        "context_latents": {
            "video": video_context_count,
            "audio": audio_context_count,
            "video_start_index": video_start_index,
            "audio_start_index": audio_start_index,
            "max_preservation_error": max(video_prefix_error, audio_prefix_error),
        },
        "appended_latents": {
            "video": int(continued_video.shape[2] - video_context_count),
            "audio": int(continued_audio.shape[2] - audio_context_count),
        },
        "merged_latents": {
            "video": list(merged_video.shape),
            "audio": list(merged_audio.shape),
            "decoded_video_frames": merged_frames,
        },
        "latent_stats": {
            "initial_video": latent_stats(initial_video),
            "initial_audio": latent_stats(initial_audio),
            "context_video": latent_stats(video_context),
            "context_audio": latent_stats(audio_context),
            "appended_video": latent_stats(continued_video[:, :, video_context_count:, :, :]),
            "appended_audio": latent_stats(continued_audio[:, :, audio_context_count:, :]),
        },
        "continuation_only_media": continuation_only_decoded["mux"],
        "media": decoded["mux"],
        "video_vae": decoded["video_vae"],
        "audio_vae": decoded["audio_vae"],
        "initial_media": initial.get("media"),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }, separators=(",", ":")), flush=True)

    del initial_video, initial_audio, video_context, audio_context
    del continued_video, continued_audio, merged_video, merged_audio
    gc.collect()


if __name__ == "__main__":
    main()
