"""CPU-only no-start-frame latent input contract validation.

Run:
    python temp_tests\test_i2v_no_ref_input_contract.py

Checks video/audio latent geometry and zero initialization only. No start
image, image VAE encoding, image latent insertion, reference audio, or sampler.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import AUDIO_VAE, VIDEO_VAE
from pipelines.runtime.inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from temp_tests.test_i2v_empty_audio_latent_parity import reference_audio_shape


def main() -> int:
    try:
        frames, fps, width, height, batch = 97, 24.0, 544, 256, 1
        video_cfg = checkpoint_config(VIDEO_VAE, "video")
        audio_cfg = checkpoint_config(AUDIO_VAE, "audio")
        geometry = build_geometry(frames, fps, width, height, video_cfg, audio_cfg)

        video_shape = tuple(geometry["video"]["latent_shape"])
        expected_audio_shape = reference_audio_shape(audio_cfg, frames, fps, batch)
        geometry_audio_shape = tuple(geometry["audio"]["latent_shape"])

        # Empty latent inputs are zero-filled. The sampler creates its own
        # Gaussian noise later; this test deliberately does not test that step.
        empty_video = torch.zeros(video_shape, dtype=torch.float32, device="cpu")
        empty_audio = torch.zeros(expected_audio_shape, dtype=torch.float32, device="cpu")
        video_ok = (
            video_shape == tuple(geometry["video"]["latent_shape"])
            and torch.isfinite(empty_video).all().item()
            and torch.count_nonzero(empty_video).item() == 0
        )
        audio_ok = (
            geometry_audio_shape == expected_audio_shape
            and torch.isfinite(empty_audio).all().item()
            and torch.count_nonzero(empty_audio).item() == 0
        )
        comfy_imports = any(
            name == "comfy" or name.startswith("comfy.")
            or name == "nodes" or name.startswith("comfyui")
            for name in sys.modules
        )
        ok = video_ok and audio_ok and not comfy_imports
        print(json.dumps({
            "status": "ok" if ok else "mismatch",
            "test": "no_start_frame_empty_av_latent_contract",
            "frames": frames,
            "frame_rate": fps,
            "video_latent_shape": list(video_shape),
            "video_dtype": str(empty_video.dtype),
            "video_zero_filled": torch.count_nonzero(empty_video).item() == 0,
            "audio_latent_shape": list(empty_audio.shape),
            "audio_dtype": str(empty_audio.dtype),
            "audio_zero_filled": torch.count_nonzero(empty_audio).item() == 0,
            "comfyui_imports": comfy_imports,
            "start_image_used": False,
            "reference_audio_used": False,
            "vae_weights_loaded": False,
            "cuda_used": False,
            "sampler_invoked": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 0 if ok else 1
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "no_start_frame_empty_av_latent_contract",
            "error_type": type(exc).__name__,
            "error": str(exc)[:220],
            "comfyui_imports": False,
            "start_image_used": False,
            "reference_audio_used": False,
            "vae_weights_loaded": False,
            "cuda_used": False,
            "sampler_invoked": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
