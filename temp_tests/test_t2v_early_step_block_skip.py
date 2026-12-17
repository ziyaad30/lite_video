"""Experiment B: four-step T2V; eight evenly spaced blocks bypassed in steps 1 and 2.

Uses the production T2VPipeline unchanged except for a temporary, test-local
wrapper around execute_block. Skipped blocks pass their video/audio hidden
states through unchanged. Steps 1-2 execute 40 real blocks each; steps 3-4
execute all 48. The wrapper is always restored, including on exceptions.
"""

# STOP: Read TODO.md and dev_notes.md before editing this project.

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

import pipelines.t2v_pipeline as t2v_module
from management.settings import (
    LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE,
)
from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig
from pipelines.runtime.generation import _ffmpeg_executable

PROMPT = "The woman says 'Hey I'm gonna let you in on a secret okay.'"
OUTPUT = ROOT / "outputs" / "t2v_early_step_block_skip_b_4step.mp4"

# Zero-based block indices: eight evenly distributed blocks across the stack.
SKIPPED_BLOCKS = {5, 11, 17, 23, 29, 35, 41, 47}
EXPECTED_EXECUTED_PER_STEP = [40, 40, 48, 48]


def _format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def progress(event):
    kind = event.get("event")
    if kind == "stage":
        print(f"[stage] {event.get('stage')}", flush=True)
    elif kind == "block_progress":
        elapsed = float(event.get("elapsed_seconds") or 0.0)
        completed = int(event.get("completed_pairs") or 0)
        total = int(event.get("total_pairs") or 0)
        eta = (elapsed * (total - completed) / completed) if completed > 0 else 0.0
        print(
            f"[step {event.get('step')}/{event.get('steps')}] "
            f"block {event.get('completed_blocks')}/{event.get('total_blocks')} "
            f"(global {completed}/{total}) | "
            f"elapsed {_format_duration(elapsed)} | ETA {_format_duration(eta)}",
            flush=True,
        )
    elif kind == "working_set_trim":
        print(
            f"[working-set] after {event.get('completed_blocks')} block-pairs "
            f"invoked={event.get('invoked')}",
            flush=True,
        )


def install_test_local_block_skip():
    """Patch only this process's T2V module for the duration of this test."""
    original = t2v_module.execute_block
    state = {
        "step": 0,
        "executed": [0, 0, 0, 0],
        "skipped": [[], [], [], []],
        "step_started": None,
        "step_seconds": [],
    }

    def execute_block_with_skip(reader, block, *args, **kwargs):
        # Production iterates block IDs in ascending order, starting at zero.
        if block == 0:
            state["step"] += 1
            if state["step"] > 4:
                raise RuntimeError("unexpected_sampler_step_count")
            state["step_started"] = time.perf_counter()

        step_index = state["step"] - 1
        if step_index < 0 or step_index >= 4:
            raise RuntimeError(f"invalid_step_for_block:{block}")

        if step_index in (0, 1) and block in SKIPPED_BLOCKS:
            state["skipped"][step_index].append(block)
            print(
                f"[block-skip] step={state['step']}/4 "
                f"block={block + 1}/48 bypassed (hidden states passed through)",
                flush=True,
            )
            video, audio = args[0], args[1]
            result = (video, audio, 0)
        else:
            result = original(reader, block, *args, **kwargs)
            state["executed"][step_index] += 1

        if block == 47:
            state["step_seconds"].append(
                round(time.perf_counter() - state["step_started"], 3)
            )
        return result

    t2v_module.execute_block = execute_block_with_skip
    return original, state


def main():
    print("[preflight] CUDA, model assets and FFmpeg", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    for name, path in (
        ("transformer", LTX_GGUF),
        ("gemma", GEMMA_GGUF),
        ("connector", CONNECTOR_PROJECTION),
        ("video_vae", VIDEO_VAE),
        ("audio_vae", AUDIO_VAE),
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name}_missing:{path}")
    ffmpeg = _ffmpeg_executable()
    print(f"[ffmpeg] {Path(ffmpeg).name}", flush=True)

    config = T2VPipelineConfig(
        width=544,
        height=256,
        num_frames=97,
        frame_rate=24.0,
        num_inference_steps=3,
        working_set_trim_interval=7,
    )
    pipeline = T2VPipeline(config)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    original_execute_block, skip_state = install_test_local_block_skip()
    started = time.perf_counter()
    try:
        print(
            "[run] Experiment B: steps 1-2 execute 40/48 blocks; "
            "steps 3-4 execute 48/48",
            flush=True,
        )
        result = pipeline(
            PROMPT,
            output_path=OUTPUT,
            output_type="path",
            return_dict=True,
            return_latents=False,
            decode_output=True,
            progress_callback=progress,
        )
    finally:
        # Do not let the experimental bypass affect any later pipeline call.
        t2v_module.execute_block = original_execute_block

    elapsed = round(time.perf_counter() - started, 3)
    if skip_state["step"] != 4:
        raise RuntimeError(f"expected_4_steps_got:{skip_state['step']}")
    if skip_state["executed"] != EXPECTED_EXECUTED_PER_STEP:
        raise RuntimeError(f"executed_block_counts_invalid:{skip_state['executed']}")
    if skip_state["skipped"] != [sorted(SKIPPED_BLOCKS), sorted(SKIPPED_BLOCKS), [], []]:
        raise RuntimeError(f"skipped_block_pattern_invalid:{skip_state['skipped']}")
    if len(skip_state["step_seconds"]) != 4:
        raise RuntimeError("step_timing_incomplete")

    if result.get("status") != "ok":
        raise RuntimeError("pipeline_status_not_ok")
    conditioning = result["conditioning"]
    if conditioning.get("context_shape") != [1, 1024, 6144]:
        raise RuntimeError("real_gemma_context_invalid")
    if not conditioning.get("child_exited_before_transformer_reader_open"):
        raise RuntimeError("conditioning_worker_lifecycle_invalid")
    if not conditioning.get("llama_cpp_absent_in_transformer_process"):
        raise RuntimeError("llama_cpp_leaked_into_transformer_process")
    if result["sampler"]["steps"] != 4:
        raise RuntimeError("sampler_did_not_run_three_steps")
    if not result["sampler"]["all_steps_finite"] or not result[
        "sampler"
    ]["all_steps_updated_both_modalities"]:
        raise RuntimeError("sampler_validation_failed")
    if result["block_step_pairs_completed"] != 192:
        raise RuntimeError("production_block_loop_pair_count_invalid")

    media = result.get("media")
    if not media or not media.get("video_stream") or not media.get("audio_stream"):
        raise RuntimeError("muxed_media_missing_stream")
    if (
        media.get("video_frames") != 97
        or media.get("width") != 544
        or media.get("height") != 256
        or media.get("fps") != 24.0
    ):
        raise RuntimeError(f"muxed_video_metadata_invalid:{media}")
    if media.get("audio_sample_rate") != 48000 or media.get("audio_channels") != 2:
        raise RuntimeError(f"muxed_audio_metadata_invalid:{media}")
    if media.get("audio_samples") != 192480:
        raise RuntimeError(f"muxed_audio_sample_count_invalid:{media}")
    if Path(media["path"]).resolve() != OUTPUT.resolve():
        raise RuntimeError("muxed_output_path_mismatch")
    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1024:
        raise RuntimeError("muxed_output_missing_or_too_small")
    if result.get("video") is not None or result.get("audio") is not None:
        raise RuntimeError("path_output_should_not_return_decoded_tensors")
    if result.get("video_vae", {}).get("status") != "ok":
        raise RuntimeError("video_vae_decode_failed")
    if result.get("audio_vae", {}).get("status") != "ok":
        raise RuntimeError("audio_vae_decode_failed")

    print("[verify] decode both streams from final MP4", flush=True)
    import subprocess
    checked = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(OUTPUT),
         "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    if checked.returncode:
        raise RuntimeError("muxed_mp4_decode_failed:" + checked.stderr[-300:])

    print(json.dumps({
        "status": "ok",
        "test": "t2v_early_step_block_skip_experiment_b_4step",
        "conditioning_source": "pipeline_owned_real_gemma_gguf_and_connector",
        "sampler_steps": 4,
        "blocks_per_step": {
            "step_1_executed": skip_state["executed"][0],
            "step_1_skipped": skip_state["skipped"][0],
            "step_2_executed": skip_state["executed"][1],
            "step_2_skipped": skip_state["skipped"][1],
            "step_3_executed": skip_state["executed"][2],
            "step_3_skipped": skip_state["skipped"][2],
            "step_4_executed": skip_state["executed"][3],
            "step_4_skipped": skip_state["skipped"][3],
        },
        "skipped_block_indices_zero_based": sorted(SKIPPED_BLOCKS),
        "per_step_seconds": skip_state["step_seconds"],
        "elapsed_seconds": elapsed,
        "media": media,
        "mp4_both_streams_decoded": True,
        "output_exists": OUTPUT.is_file(),
        "output_bytes": OUTPUT.stat().st_size,
        "working_set_trim": result.get("working_set_trim"),
        "peak_cuda_bytes": result["cuda"]["peak_allocated"],
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
