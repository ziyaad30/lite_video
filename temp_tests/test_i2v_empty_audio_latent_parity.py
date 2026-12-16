"""CPU-only parity probe for LTXVEmptyLatentAudio construction.

Run from the repository root:
    python temp_tests\\test_i2v_empty_audio_latent_parity.py

Reads only Audio VAE safetensors metadata. It does not instantiate/load VAE
weights or import ComfyUI. The reference mirrors the node's zero-tensor shape
contract and AudioVAE frame-to-latent count formula.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from management.settings import AUDIO_VAE, VIDEO_VAE
from pipelines.runtime.inspect_t2v_latent_geometry import (
    build_geometry,
    checkpoint_config,
)


def reference_audio_shape(audio_config: dict, frames: int, fps: float, batch: int):
    audio_cfg = audio_config["audio_vae"]["model"]["params"]
    ddconfig = audio_cfg["ddconfig"]
    sample_rate = int(audio_cfg["sampling_rate"])
    hop = int(audio_config["audio_vae"]["preprocessing"]["stft"]["hop_length"])
    latent_downsample = 4
    channels = int(ddconfig["z_channels"])
    frequency = int(ddconfig["mel_bins"]) // latent_downsample
    latents_per_second = sample_rate / hop / latent_downsample
    latent_frames = round((frames / fps) * latents_per_second)
    return (batch, channels, latent_frames, frequency)


def main() -> int:
    try:
        frames, fps, width, height, batch = 97, 24.0, 544, 256, 1
        audio_config = checkpoint_config(AUDIO_VAE, "audio")
        video_config = checkpoint_config(VIDEO_VAE, "video")
        geometry = build_geometry(
            frames, fps, width, height, video_config, audio_config
        )
        expected_shape = reference_audio_shape(audio_config, frames, fps, batch)
        geometry_shape = tuple(geometry["audio"]["latent_shape"])
        # LTXVEmptyLatentAudio returns a zero-filled samples tensor plus type.
        samples = torch.zeros(expected_shape, dtype=torch.float32, device="cpu")
        shape_equal = geometry_shape == expected_shape
        finite = bool(torch.isfinite(samples).all().item())
        zero_filled = bool(torch.count_nonzero(samples).item() == 0)
        ok = shape_equal and finite and zero_filled and samples.dtype == torch.float32
        print(json.dumps({
            "status": "ok" if ok else "mismatch",
            "test": "i2v_empty_audio_latent_parity",
            "frames": frames,
            "frame_rate": fps,
            "audio_latent_shape": list(samples.shape),
            "geometry_shape": list(geometry_shape),
            "dtype": str(samples.dtype),
            "device": str(samples.device),
            "shape_equal": shape_equal,
            "finite": finite,
            "zero_filled": zero_filled,
            "type": "audio",
            "comfyui_imports": False,
            "vae_weights_loaded": False,
            "cuda_used": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 0 if ok else 1
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "i2v_empty_audio_latent_parity",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
            "comfyui_imports": False,
            "vae_weights_loaded": False,
            "cuda_used": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
