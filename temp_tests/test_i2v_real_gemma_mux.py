"""Real-image I2V integration: Gemma, 48 AV blocks, VAE decode, and MP4 mux.

Run from the repository root:
    python temp_tests\test_i2v_real_gemma_mux.py

Uses the user's supplied start image and prompt. Reference audio is not used.
No ComfyUI imports and no intermediate latent files are written.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.i2v_pipeline import I2VPipeline, I2VPipelineConfig
from pipelines.runtime.generation import _ffmpeg_executable


IMAGE = Path(r"C:\Users\User\PycharmProjects\WAN_VIDEO\frames\Testing\start_frame.png")
PROMPT = "the woman looks at the camera and says 'Well, sure looks like it works' and she giggles."
OUTPUT = REPO_ROOT / "outputs" / "i2v_start_frame_test.mp4"
WIDTH, HEIGHT, FRAMES, FPS, STEPS = 544, 256, 97, 24.0, 4


def progress(event: dict) -> None:
    kind = event.get("event")
    if kind == "stage":
        print(f"[stage] {event.get('stage')}", flush=True)
    elif kind == "block_progress":
        completed = int(event.get("completed_blocks", 0))
        total = int(event.get("total_blocks", 0))
        pairs = int(event.get("completed_pairs", 0))
        if completed % 7 == 0 or completed == total:
            step = int(event.get("step", 0))
            print(
                f"[step {step}/{STEPS}] block {completed}/{total} "
                f"(pair {pairs}/{event.get('total_pairs')})",
                flush=True,
            )
        if pairs and pairs % 7 == 0:
            print(f"[memory] Windows working-set trim checkpoint: {pairs} blocks", flush=True)


def main() -> int:
    try:
        if not IMAGE.is_file():
            raise FileNotFoundError(f"reference_image_not_found: {IMAGE}")
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.unlink(missing_ok=True)

        config = I2VPipelineConfig(
            width=WIDTH,
            height=HEIGHT,
            num_frames=FRAMES,
            frame_rate=FPS,
            num_inference_steps=STEPS,
            seed=1234,
            safety_free_mib=512,
            output_dir=OUTPUT.parent,
        )
        pipeline = I2VPipeline(config)
        print(
            f"[start] I2V image={IMAGE} output={OUTPUT} "
            f"size={WIDTH}x{HEIGHT} frames={FRAMES} fps={FPS} steps={STEPS}",
            flush=True,
        )
        result = pipeline(
            PROMPT,
            IMAGE,
            output_path=OUTPUT,
            output_type="path",
            return_dict=True,
            progress_callback=progress,
        )

        media = result.get("media") or {}
        conditioning = result.get("official_conditioning") or {}
        sampler = result.get("sampler") or {}
        image_encode = result.get("image_encode") or {}
        if not OUTPUT.is_file():
            raise RuntimeError("i2v_mp4_output_missing")
        if result.get("status") != "ok" or result.get("pipeline") != "i2v":
            raise RuntimeError("i2v_pipeline_result_invalid")
        if not result.get("text_conditioning", {}).get("real_gemma_connector_context"):
            raise RuntimeError("real_gemma_conditioning_not_confirmed")
        if result.get("block_step_pairs_completed") != 48 * STEPS:
            raise RuntimeError("i2v_block_step_pair_count_invalid")
        if conditioning.get("latent_index") != 0 or conditioning.get("denoise_mask_first_latent") != 0.0:
            raise RuntimeError("first_frame_conditioning_contract_invalid")
        if not sampler.get("first_latent_exact_after_every_step"):
            raise RuntimeError("first_latent_not_pinned_exactly")
        if not media.get("video_stream") or not media.get("audio_stream"):
            raise RuntimeError("i2v_mp4_missing_video_or_audio_stream")

        ffmpeg = _ffmpeg_executable()
        decoded = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(OUTPUT), "-f", "null", "-"],
            capture_output=True, text=True, check=False,
        )
        if decoded.returncode != 0:
            raise RuntimeError("i2v_mp4_stream_decode_failed:" + decoded.stderr[-500:])

        summary = {
            "status": "ok",
            "test": "i2v_real_gemma_mux",
            "image": str(IMAGE),
            "prompt": PROMPT,
            "reference_audio": False,
            "image_encode": image_encode,
            "first_latent_exact_after_every_step": True,
            "conditioning": conditioning,
            "conditioning_source": "pipeline_owned_real_gemma_gguf_and_connector",
            "transformer_blocks": len(result.get("blocks", [])),
            "sampler_steps": STEPS,
            "block_step_pairs": result.get("block_step_pairs_completed"),
            "video_vae": result.get("video_vae"),
            "audio_vae": result.get("audio_vae"),
            "media": media,
            "mp4_both_streams_decoded": True,
            "output_exists": OUTPUT.is_file(),
            "output_bytes": OUTPUT.stat().st_size,
            "peak_cuda_mb": result.get("cuda", {}).get("peak_allocated_mb"),
            "elapsed_seconds": result.get("elapsed_seconds"),
            "latent_file_written": False,
        }
        print(json.dumps(summary, separators=(",", ":"), sort_keys=True), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "i2v_real_gemma_mux",
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
            "image": str(IMAGE),
            "output": str(OUTPUT),
            "latent_file_written": False,
        }, separators=(",", ":"), sort_keys=True), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
