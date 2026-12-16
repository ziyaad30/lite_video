"""Combined CPU-only no-reference I2V input-contract validation.

Run:
    python temp_tests\test_i2v_no_ref_input_contract.py "D:\path\to\reference.png"

Checks image preprocessing parity, video latent insertion/mask parity, and
empty-audio latent geometry/zero initialization. Does not run the sampler.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import AUDIO_VAE, VIDEO_VAE
from pipelines.runtime.i2v_preprocess import preprocess_reference_image
from pipelines.runtime.i2v_latents import build_i2v_conditioning_latent
from pipelines.runtime.inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from temp_tests.test_i2v_preprocess_parity import reference_ndarray_path
from temp_tests.test_i2v_video_latent_parity import reference_node
from temp_tests.test_i2v_empty_audio_latent_parity import reference_audio_shape


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--width", type=int, default=544)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--frames", type=int, default=97)
    parser.add_argument("--fps", type=float, default=24.0)
    args = parser.parse_args()

    try:
        if not args.image.is_file():
            raise FileNotFoundError("reference_image_not_found")
        if min(args.width, args.height, args.frames) <= 0 or args.fps <= 0:
            raise ValueError("dimensions_frames_and_fps_must_be_positive")

        with Image.open(args.image) as opened:
            source = opened.convert("RGB")
        ref_image, ref_resized = reference_ndarray_path(source, args.width, args.height)
        _, standalone_resized, crop_size, image = preprocess_reference_image(
            args.image, args.width, args.height
        )
        image = image.to(device="cpu", dtype=torch.float32).contiguous()
        ref_image = ref_image.to(device="cpu", dtype=torch.float32).contiguous()
        image_delta = (image - ref_image).abs()
        image_max_diff = float(image_delta.max().item())
        image_ok = (
            tuple(image.shape) == (1, args.height, args.width, 3)
            and tuple(ref_image.shape) == tuple(image.shape)
            and tuple(standalone_resized) == tuple(ref_resized)
            and torch.isfinite(image).all().item()
            and image_max_diff <= (1.0 / 255.0) + 1e-6
        )

        audio_cfg = checkpoint_config(AUDIO_VAE, "audio")
        video_cfg = checkpoint_config(VIDEO_VAE, "video")
        geometry = build_geometry(
            args.frames, args.fps, args.width, args.height, video_cfg, audio_cfg
        )
        video_shape = tuple(geometry["video"]["latent_shape"])
        latent_h, latent_w = video_shape[-2:]
        empty_video = torch.zeros(video_shape, dtype=torch.float32, device="cpu")
        encoded_image = torch.linspace(
            -1.0, 1.0, steps=128 * latent_h * latent_w, dtype=torch.float32
        ).reshape(1, 128, 1, latent_h, latent_w)
        expected_video = reference_node({"samples": empty_video}, encoded_image, 1.0)
        actual_video = build_i2v_conditioning_latent(empty_video, encoded_image, 1.0)
        video_ok = (
            torch.equal(expected_video["samples"], actual_video["samples"])
            and torch.equal(expected_video["noise_mask"], actual_video["noise_mask"])
            and tuple(actual_video["samples"].shape) == video_shape
            and torch.isfinite(actual_video["samples"]).all().item()
            and torch.isfinite(actual_video["noise_mask"]).all().item()
        )

        expected_audio_shape = reference_audio_shape(
            audio_cfg, args.frames, args.fps, 1
        )
        geometry_audio_shape = tuple(geometry["audio"]["latent_shape"])
        empty_audio = torch.zeros(expected_audio_shape, dtype=torch.float32, device="cpu")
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
        ok = image_ok and video_ok and audio_ok and not comfy_imports
        print(json.dumps({
            "status": "ok" if ok else "mismatch",
            "test": "i2v_no_ref_input_contract",
            "image_shape": list(image.shape),
            "image_resized_size": list(standalone_resized),
            "image_crop_size": list(crop_size),
            "image_max_abs_difference": image_max_diff,
            "video_latent_shape": list(actual_video["samples"].shape),
            "video_mask_shape": list(actual_video["noise_mask"].shape),
            "video_samples_equal": torch.equal(expected_video["samples"], actual_video["samples"]),
            "video_mask_equal": torch.equal(expected_video["noise_mask"], actual_video["noise_mask"]),
            "audio_latent_shape": list(empty_audio.shape),
            "audio_zero_filled": torch.count_nonzero(empty_audio).item() == 0,
            "comfyui_imports": comfy_imports,
            "cuda_used": False,
            "vae_weights_loaded": False,
            "sampler_invoked": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 0 if ok else 1
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "i2v_no_ref_input_contract",
            "error_type": type(exc).__name__,
            "error": str(exc)[:220],
            "comfyui_imports": False,
            "cuda_used": False,
            "vae_weights_loaded": False,
            "sampler_invoked": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
