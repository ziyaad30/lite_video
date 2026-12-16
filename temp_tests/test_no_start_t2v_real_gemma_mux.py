"""No-start T2V end-to-end MP4 export: real Gemma, sampler, VAEs, encode and mux.

Writes one test MP4 under outputs/. It does not write latent/intermediate files.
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
from pipelines.runtime.generation import _ffmpeg_executable

PROMPT = "A red fox walking through a quiet snowy forest at sunrise."
OUTPUT = ROOT / "outputs" / "no_start_t2v_mux_test.mp4"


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
        width=544, height=256, num_frames=97, frame_rate=24.0,
        num_inference_steps=1, working_set_trim_interval=7,
    )
    pipeline = T2VPipeline(config)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    print("[run] real Gemma + 48 blocks + sampler + VAEs + H.264/AAC MP4 mux", flush=True)
    result = pipeline(
        PROMPT,
        output_path=OUTPUT,
        output_type="path",
        return_dict=True,
        return_latents=False,
        decode_output=True,
        progress_callback=progress,
    )

    if result.get("status") != "ok":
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

    media = result.get("media")
    if not media or not media.get("video_stream") or not media.get("audio_stream"):
        raise RuntimeError("muxed_media_missing_stream")
    if media.get("video_frames") != 97 or media.get("width") != 544 or media.get("height") != 256:
        raise RuntimeError(f"muxed_video_metadata_invalid:{media}")
    if media.get("fps") != 24.0:
        raise RuntimeError(f"muxed_video_fps_invalid:{media.get('fps')}")
    if media.get("audio_sample_rate") != 48000 or media.get("audio_channels") != 2:
        raise RuntimeError(f"muxed_audio_metadata_invalid:{media}")
    if media.get("audio_samples") != 192480:
        raise RuntimeError(f"muxed_audio_sample_count_invalid:{media.get('audio_samples')}")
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
    probe = torch  # Keep torch imported only for the model/test validation above.
    import subprocess
    checked = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(OUTPUT),
         "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if checked.returncode:
        raise RuntimeError("muxed_mp4_decode_failed:" + checked.stderr[-300:])

    print(json.dumps({
        "status": "ok",
        "test": "no_start_t2v_real_gemma_mux",
        "conditioning_source": "pipeline_owned_real_gemma_gguf_and_connector",
        "transformer_blocks": 48,
        "sampler_steps": result["sampler"]["steps"],
        "video_vae": result["video_vae"],
        "audio_vae": result["audio_vae"],
        "media": media,
        "mp4_both_streams_decoded": True,
        "output_exists": OUTPUT.is_file(),
        "output_bytes": OUTPUT.stat().st_size,
        "latent_file_written": False,
        "peak_cuda_bytes": result["cuda"]["peak_allocated"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
