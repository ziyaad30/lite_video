"""No-start T2V full generation including real video/audio VAE decode.

Runs pipeline-owned Gemma conditioning, the 48-block paired transformer,
one sampler step, then both standalone VAEs. No output media or latent files
are requested; decoded tensors are returned in memory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from management.settings import (
    LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE,
)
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
    print("[preflight] CUDA and all model assets", flush=True)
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

    config = T2VPipelineConfig(
        width=544,
        height=256,
        num_frames=97,
        frame_rate=24.0,
        num_inference_steps=1,
        working_set_trim_interval=7,
    )
    pipeline = T2VPipeline(config)
    print("[run] real Gemma + 48 blocks + sampler + video/audio VAE decode", flush=True)
    result = pipeline(
        PROMPT,
        output_type="pt",
        return_dict=True,
        return_latents=False,
        decode_output=True,
        progress_callback=progress,
    )

    if result["status"] != "ok":
        raise RuntimeError("pipeline_status_not_ok")
    conditioning = result["conditioning"]
    if conditioning.get("context_shape") != [1, 1024, 6144]:
        raise RuntimeError("real_gemma_context_invalid")
    if not conditioning.get("child_exited_before_transformer_reader_open"):
        raise RuntimeError("conditioning_worker_lifecycle_invalid")
    if not conditioning.get("llama_cpp_absent_in_transformer_process"):
        raise RuntimeError("llama_cpp_leaked_into_transformer_process")
    if result["block_step_pairs_completed"] != 48:
        raise RuntimeError("expected_48_transformer_blocks")
    if not result["sampler"]["all_steps_finite"] or not result[
        "sampler"
    ]["all_steps_updated_both_modalities"]:
        raise RuntimeError("sampler_validation_failed")

    video_meta, audio_meta = result["video_vae"], result["audio_vae"]
    video, audio = result["video"], result["audio"]
    if not video_meta or video_meta.get("status") != "ok":
        raise RuntimeError("video_vae_decode_failed")
    if not audio_meta or audio_meta.get("status") != "ok":
        raise RuntimeError("audio_vae_decode_failed")
    expected_video = [1, 97, 256, 544, 3]
    if video_meta.get("shape") != expected_video:
        raise RuntimeError(f"video_decode_shape_invalid:{video_meta.get('shape')}")
    if list(video.shape) != expected_video:
        raise RuntimeError(f"video_return_shape_invalid:{list(video.shape)}")
    if not torch.isfinite(video).all():
        raise RuntimeError("decoded_video_non_finite")
    if audio.ndim != 3 or audio.shape[0] != 1 or audio.shape[1] != 2:
        raise RuntimeError(f"decoded_audio_shape_invalid:{list(audio.shape)}")
    if list(audio.shape) != audio_meta.get("shape"):
        raise RuntimeError("audio_metadata_shape_mismatch")
    if not torch.isfinite(audio).all():
        raise RuntimeError("decoded_audio_non_finite")
    if result["media"] is not None:
        raise RuntimeError("unexpected_media_file_output")
    if result["video_vae"].get("status") != "ok":
        raise RuntimeError("video_vae_status_invalid")

    print(json.dumps({
        "status": "ok",
        "test": "no_start_t2v_real_gemma_vae_decode",
        "conditioning_source": "pipeline_owned_real_gemma_gguf_and_connector",
        "transformer_blocks": 48,
        "sampler_steps": result["sampler"]["steps"],
        "video_vae": video_meta,
        "audio_vae": audio_meta,
        "decoded_video_finite": True,
        "decoded_audio_finite": True,
        "audio_sample_rate": result["audio_sample_rate"],
        "video_output_shape": list(video.shape),
        "audio_output_shape": list(audio.shape),
        "media_file_written": False,
        "latent_file_written": False,
        "peak_cuda_bytes": result["cuda"]["peak_allocated"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
