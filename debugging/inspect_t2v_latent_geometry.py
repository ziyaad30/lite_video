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
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safetensors import safe_open

from management.settings import VIDEO_VAE, AUDIO_VAE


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
    duration = frames / fps
    audio_t = round(duration * audio_latents_per_second)

    video_shape = [1, video_channels, video_t, video_h, video_w]
    audio_shape = [1, audio_channels, audio_t, audio_freq]
    return {
        "input": {"frames": frames, "fps": fps, "width": width,
                  "height": height, "duration_seconds": duration},
        "video": {
            "latent_shape": video_shape,
            "transformer_tokens": video_t * video_h * video_w,
            "compression": {"temporal": 8, "height": 32, "width": 32},
        },
        "audio": {
            "latent_shape": audio_shape,
            "transformer_tokens": audio_t,
            "features_per_token": audio_channels * audio_freq,
            "sample_rate": sample_rate,
            "mel_hop_length": hop,
            "latent_downsample_factor": latent_downsample,
            "latents_per_second": audio_latents_per_second,
        },
        "notes": [
            "Geometry only; no noise tensors are allocated.",
            "Video T uses the uploaded runtime's causal floor((F+7)/8) rule.",
            "Audio T uses the uploaded AudioVAE round(duration*latents_per_second) rule.",
            "This does not establish transformer timestep/modulation or noise dtype.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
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
