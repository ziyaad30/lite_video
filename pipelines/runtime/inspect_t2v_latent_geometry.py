"""CPU-only LTX-2.3 T2V latent geometry check.

Reads safetensors metadata only. Does not instantiate either VAE, read tensor
payloads, import PyTorch, allocate CUDA memory, or write latent tensors.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Running ``python debugging\\script.py`` sets sys.path[0] to debugging/.
# Add the checkout root so the shared management settings package is importable.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safetensors import safe_open

from ...management.settings import VIDEO_VAE, AUDIO_VAE


def checkpoint_config(path: Path, kind: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with safe_open(str(path), framework="np", device="cpu") as f:
        raw = (f.metadata() or {}).get("config")
    if not raw:
        raise ValueError(f"{kind} checkpoint has no config metadata")
    root = json.loads(raw)
    return root.get("vae", root) if kind == "video" else root


def build_geometry(frames: int, fps: float, width: int, height: int,
                   video_config: dict, audio_config: dict) -> dict:
    if frames <= 0 or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("frames, fps, width and height must be positive")
    if frames < 9 or frames > 481 or (frames - 9) % 8:
        raise ValueError("frames_must_be_9_plus_8k_between_9_and_481")
    if width % 32 or height % 32:
        raise ValueError("width and height must be divisible by 32")

    video_channels = int(video_config["latent_channels"])
    video_t = max(0, math.floor((frames + 7) / 8))
    video_h, video_w = height // 32, width // 32

    audio_cfg = audio_config["audio_vae"]["model"]["params"]
    dd = audio_cfg["ddconfig"]
    sample_rate = int(audio_cfg["sampling_rate"])
    hop = int(audio_config["audio_vae"]["preprocessing"]["stft"]["hop_length"])
    latent_downsample = 4
    audio_channels = int(dd["z_channels"])
    audio_freq = int(dd["mel_bins"]) // latent_downsample
    audio_latents_per_second = sample_rate / hop / latent_downsample
    # Match AudioVAE.num_of_latents_from_frames() exactly. Its input is the
    # frame COUNT, not the last frame timestamp (frames - 1) / fps.
    duration = frames / fps
    frame_timestamp_span = max(0, frames - 1) / fps
    audio_t = round(duration * audio_latents_per_second)

    # Reproduce the causal patchifier interval endpoints in seconds.
    video_temporal_scale = 8
    video_decoded_frames = video_t * video_temporal_scale - (video_temporal_scale - 1)
    video_position_start = max(0, 1 - video_temporal_scale) / fps
    video_position_end = max(0, video_t * video_temporal_scale + 1 - video_temporal_scale) / fps
    audio_position_start = max(0, 1 - latent_downsample) * hop / sample_rate
    audio_position_end = max(0, audio_t * latent_downsample + 1 - latent_downsample) * hop / sample_rate
    audio_output_mel_frames = audio_t * latent_downsample - (latent_downsample - 1)
    audio_output_duration = audio_output_mel_frames * hop / sample_rate

    video_shape = [1, video_channels, video_t, video_h, video_w]
    audio_shape = [1, audio_channels, audio_t, audio_freq]
    return {
        "input": {"frames": frames, "fps": fps, "width": width,
                  "height": height, "duration_seconds": duration},
        "video": {
            "latent_shape": video_shape,
            "transformer_tokens": video_t * video_h * video_w,
            "decoded_frames": video_decoded_frames,
            "requested_frame_count_roundtrips_exactly": video_decoded_frames == frames,
            "rope_temporal_bounds_seconds": [video_position_start, video_position_end],
            "compression": {"temporal": video_temporal_scale, "height": 32, "width": 32},
        },
        "audio": {
            "latent_shape": audio_shape,
            "transformer_tokens": audio_t,
            "features_per_token": audio_channels * audio_freq,
            "sample_rate": sample_rate,
            "mel_hop_length": hop,
            "latent_downsample_factor": latent_downsample,
            "latents_per_second": audio_latents_per_second,
            "rope_temporal_bounds_seconds": [audio_position_start, audio_position_end],
            "decoded_mel_frames": audio_output_mel_frames,
            "decoded_duration_seconds": audio_output_duration,
        },
        "av_cross_attention": {
            "video_to_audio": {
                "query_tokens": audio_t,
                "key_value_tokens": video_t * video_h * video_w,
            },
            "audio_to_video": {
                "query_tokens": video_t * video_h * video_w,
                "key_value_tokens": audio_t,
            },
            "logical_query_key_pairs_per_direction_per_head": (video_t * video_h * video_w) * audio_t,
            "temporal_attention_mask": False,
            "position_encoding": "separate 1D temporal RoPE for each modality; query and key use their own time bounds",
            "cross_rope_max_position_seconds": 20,
            "note": "Full cross-modal token attention; RoPE supplies relative temporal phase, not a hard time-window mask. Per-query perturbation masks are a separate mechanism.",
        },
        "temporal_alignment": {
            "last_video_frame_timestamp_span_seconds": frame_timestamp_span,
            "video_frame_count_duration_seconds": duration,
            "video_rope_support_seconds": video_position_end - video_position_start,
            "audio_rope_support_seconds": audio_position_end - audio_position_start,
            "audio_minus_video_rope_end_seconds": audio_position_end - video_position_end,
            "audio_minus_last_video_frame_timestamp_seconds": audio_position_end - frame_timestamp_span,
            "audio_minus_video_frame_count_duration_seconds": audio_output_duration - duration,
            "audio_latent_nominal_step_seconds": 1.0 / audio_latents_per_second,
            "video_latent_nominal_step_seconds": video_temporal_scale / fps,
        },
        "notes": [
            "Geometry and causal time-bound audit only; no noise tensors are allocated.",
            "Video T follows StandaloneVideoVAE.downscale_ratio; decode length is T*8-7.",
            "Audio T follows AudioVAE.num_of_latents_from_frames exactly: round((frames/fps)*latents_per_second).",
            "Video and audio token counts are not expected to match; their RoPE bounds are expressed in seconds and reported above.",
            "Frame timestamp span is (frames-1)/fps; frame-count duration is frames/fps. They are distinct conventions.",
            "Audio decode support follows the causal target length T*4-3 mel frames.",
            "This does not establish transformer timestep/modulation or noise dtype.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=73)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    args = parser.parse_args()
    try:
        video = checkpoint_config(VIDEO_VAE, "video")
        audio = checkpoint_config(AUDIO_VAE, "audio")
        result = build_geometry(args.frames, args.fps, args.width, args.height,
                                video, audio)
        print(json.dumps({"status": "ok", "test": "t2v_latent_geometry",
                          **result}, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "test": "t2v_latent_geometry",
                          "error": type(exc).__name__, "detail": str(exc)[:300]},
                         separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
