"""Full real-Gemma TIA2V reference-audio generation and MP4 regression."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pipelines.tia2v_pipeline import TIA2VPipeline, TIA2VPipelineConfig
from pipelines.runtime.generation import _ffmpeg_executable


IMAGE = Path(r"C:\Users\User\PycharmProjects\WAN_VIDEO\frames\Testing\start_frame.png")
AUDIO = Path(r"C:\Users\User\PycharmProjects\Text2Video\output.wav")
OUTPUT = Path("outputs/tia2v_reference_audio_test.mp4")
PROMPT = "The woman speaks with basic hand gestures."


def emit(event):
    if event.get("event") in {"stage", "block_progress", "working_set_trim"}:
        print(json.dumps(event, separators=(",", ":")), flush=True)


def main():
    for path in (IMAGE, AUDIO):
        if not path.is_file():
            raise FileNotFoundError(str(path))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    config = TIA2VPipelineConfig(
        width=544,
        height=256,
        frame_rate=24.0,
        num_inference_steps=2,
        working_set_trim_interval=7,
    )
    pipeline = TIA2VPipeline(config)
    print(json.dumps({
        "event": "test_start",
        "test": "tia2v_real_gemma_reference_audio_mux",
        "prompt": PROMPT,
        "image": str(IMAGE),
        "audio": str(AUDIO),
        "steps": config.num_inference_steps,
        "width": config.width,
        "height": config.height,
        "fps": config.frame_rate,
    }, separators=(",", ":")), flush=True)

    result = pipeline(
        PROMPT,
        AUDIO,
        image=IMAGE,
        output_path=OUTPUT,
        output_type="path",
        progress_callback=emit,
    )
    media = result.get("media") or {}
    reference = result.get("reference_audio") or {}
    trims = (result.get("working_set_trim") or {}).get("events", [])
    expected_pairs = len(result.get("blocks", [])) * config.num_inference_steps
    if result.get("status") != "ok":
        raise RuntimeError("tia2v_pipeline_status_not_ok")
    if result.get("block_step_pairs_completed") != expected_pairs:
        raise RuntimeError("tia2v_block_step_pair_count_invalid")
    if not reference.get("latent_preserved_exact_after_every_step"):
        raise RuntimeError("reference_audio_latent_not_preserved")
    if not reference.get("source_wav_muxed_unchanged"):
        raise RuntimeError("original_reference_wav_not_muxed")
    if not media.get("video_stream") or not media.get("audio_stream"):
        raise RuntimeError("mux_missing_av_stream")
    if not media.get("audio_is_original_reference"):
        raise RuntimeError("mux_audio_source_not_original_wav")
    if not OUTPUT.is_file() or OUTPUT.stat().st_size < 1024:
        raise RuntimeError("output_mp4_missing_or_too_small")

    ffmpeg = _ffmpeg_executable()
    decoded = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(OUTPUT), "-map", "0:v:0",
         "-map", "0:a:0", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if decoded.returncode:
        raise RuntimeError("ffmpeg_av_decode_failed:" + decoded.stderr[-240:])

    print(json.dumps({
        "status": "ok",
        "test": "tia2v_real_gemma_reference_audio_mux",
        "pipeline": result.get("pipeline"),
        "image_conditioned": True,
        "audio_duration_seconds": result.get("requested_audio_duration_seconds"),
        "video_duration_seconds": result.get("video_duration_seconds"),
        "frames": media.get("video_frames"),
        "width": media.get("width"),
        "height": media.get("height"),
        "fps": media.get("fps"),
        "steps": result.get("sampler", {}).get("step_count"),
        "blocks": len(result.get("blocks", [])),
        "block_step_pairs": result.get("block_step_pairs_completed"),
        "reference_audio_latent_exact": reference.get("latent_preserved_exact_after_every_step"),
        "original_wav_muxed": media.get("audio_is_original_reference"),
        "working_set_trim_events": len(trims),
        "ffmpeg_decoded_both_streams": True,
        "output": str(OUTPUT.resolve()),
        "output_bytes": OUTPUT.stat().st_size,
        "latent_file_written": False,
        "elapsed_seconds": result.get("elapsed_seconds"),
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
