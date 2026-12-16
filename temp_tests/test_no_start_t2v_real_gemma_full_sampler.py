"""End-to-end no-start T2V: real Gemma conditioning, all 48 blocks, one sampler step.

This intentionally stops before VAE decode. It validates the complete real
conditioning -> paired transformer -> denoising update path without writing
media or latent files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from management.settings import LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION
from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig

PROMPT = "A red fox walking through a quiet snowy forest at sunrise."


def progress(event):
    kind = event.get("event")
    if kind == "stage":
        print(f"[stage] {event.get('stage')}", flush=True)
    elif kind == "block_progress":
        print(
            f"[step {event.get('step')}/{event.get('steps')}] "
            f"block {event.get('completed_blocks')}/{event.get('total_blocks')} "
            f"(global {event.get('completed_pairs')}/{event.get('total_pairs')})",
            flush=True,
        )
    elif kind == "working_set_trim":
        print(
            f"[working-set] after {event.get('completed_blocks')} blocks "
            f"invoked={event.get('invoked')}",
            flush=True,
        )


def main():
    print("[preflight] CUDA and model assets", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    for name, path in (
        ("transformer", LTX_GGUF),
        ("gemma", GEMMA_GGUF),
        ("connector", CONNECTOR_PROJECTION),
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name}_missing:{path}")

    config = T2VPipelineConfig(
        width=544,
        height=256,
        num_frames=97,
        frame_rate=24.0,
        num_inference_steps=1,
        working_set_trim_interval=7,
    )
    pipeline = T2VPipeline(config)
    print("[run] real Gemma conditioning + all 48 paired blocks + sampler", flush=True)
    result = pipeline(
        PROMPT,
        output_type="pt",
        return_dict=True,
        return_latents=True,
        decode_output=False,
        progress_callback=progress,
    )

    conditioning = result["conditioning"]
    geometry = result["production_geometry"]
    sampler = result["sampler"]
    trim = result["working_set_trim"]
    if result["status"] != "ok":
        raise RuntimeError("pipeline_status_not_ok")
    if conditioning.get("external_conditioning"):
        raise RuntimeError("expected_pipeline_owned_real_gemma_conditioning")
    if conditioning.get("context_shape") != [1, 1024, 6144]:
        raise RuntimeError("real_gemma_context_shape_invalid")
    if not conditioning.get("isolated_child_process") or not conditioning.get(
        "child_exited_before_transformer_reader_open"
    ):
        raise RuntimeError("conditioning_worker_lifecycle_invalid")
    if not conditioning.get("llama_cpp_absent_in_transformer_process"):
        raise RuntimeError("llama_cpp_leaked_into_transformer_process")
    if result["block_step_pairs_completed"] != 48 or result[
        "block_step_pairs_total"
    ] != 48:
        raise RuntimeError("expected_exactly_48_block_step_pairs")
    if sampler["steps"] != 1 or not sampler["all_steps_finite"]:
        raise RuntimeError("sampler_step_validation_failed")
    if not sampler["all_steps_updated_both_modalities"]:
        raise RuntimeError("sampler_did_not_update_both_modalities")
    if geometry["video_latent_final"] != geometry["video_latent"]:
        raise RuntimeError("video_latent_shape_changed")
    if geometry["audio_latent_final"] != geometry["audio_latent"]:
        raise RuntimeError("audio_latent_shape_changed")
    video = result["latents"]["video"]
    audio = result["latents"]["audio"]
    if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
        raise RuntimeError("final_latents_non_finite")
    if result["video_vae"] is not None or result["audio_vae"] is not None:
        raise RuntimeError("decode_must_remain_disabled")
    if trim["interval"] != 7:
        raise RuntimeError("working_set_trim_interval_invalid")
    if sys.platform == "win32":
        expected_trims = [7, 14, 21, 28, 35, 42]
        actual_trims = [item["completed_blocks"] for item in trim["events"]]
        if actual_trims != expected_trims or not all(
            item["invoked"] for item in trim["events"]
        ):
            raise RuntimeError("working_set_trim_cadence_invalid")
    if "llama_cpp" in sys.modules:
        raise RuntimeError("llama_cpp_present_after_pipeline")

    print(json.dumps({
        "status": "ok",
        "test": "no_start_t2v_real_gemma_full_sampler",
        "conditioning_source": "pipeline_owned_real_gemma_gguf_and_connector",
        "conditioning_context_shape": conditioning.get("context_shape"),
        "conditioning_child_exited_before_transformer": True,
        "llama_cpp_absent_in_transformer_process": True,
        "transformer_blocks": 48,
        "block_step_pairs": result["block_step_pairs_completed"],
        "sampler_steps": sampler["steps"],
        "sampler_finite": sampler["all_steps_finite"],
        "both_modalities_updated": sampler["all_steps_updated_both_modalities"],
        "video_latent_shape": geometry["video_latent_final"],
        "audio_latent_shape": geometry["audio_latent_final"],
        "final_latents_finite": True,
        "working_set_trim_interval": trim["interval"],
        "working_set_trim_events": trim["events"],
        "vae_decode": False,
        "files_written": False,
        "peak_cuda_bytes": result["cuda"]["peak_allocated"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
