# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated I2V reference-image preprocessing and Video VAE encode test.

Order: RGB -> Scalerack Magic Kernel Sharp cover resize -> center crop -> VAE encode.
Run from the repository root:
    python debugging\\test_i2v_resize_crop_encode.py "C:\\path\\to\\reference.png" --width 512 --height 288
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import VIDEO_VAE
from VAE.standalone_video_vae.runtime import StandaloneVideoVAE


def cover_dimensions(source_width: int, source_height: int, target_width: int, target_height: int) -> tuple[int, int]:
    """Smallest integer dimensions that cover the target without changing aspect ratio."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source image dimensions must be positive.")
    if source_width * target_height >= source_height * target_width:
        # Source is at least as wide as target: fit target height exactly.
        return math.ceil(source_width * target_height / source_height), target_height
    # Source is taller/narrower: fit target width exactly.
    return target_width, math.ceil(source_height * target_width / source_width)


def preprocess_reference_image(image_path: Path, target_width: int, target_height: int):
    with Image.open(image_path) as opened:
        original = opened.convert("RGB")

    original_size = original.size
    resized_width, resized_height = cover_dimensions(
        original.width, original.height, target_width, target_height
    )

    # This is the actual Scalerack API; do not substitute Pillow/torch resizing.
    import scalerack

    resized = scalerack.magic_kernel_sharp(
        original,
        width=resized_width,
        height=resized_height,
        version=2021,
    )
    if not isinstance(resized, Image.Image):
        raise TypeError(
            "Scalerack magic_kernel_sharp did not return a Pillow image: "
            f"{type(resized).__name__}"
        )
    resized = resized.convert("RGB")

    if resized.width < target_width or resized.height < target_height:
        raise RuntimeError(
            f"Scalerack result does not cover target: {resized.size} vs "
            f"{target_width}x{target_height}"
        )

    left = (resized.width - target_width) // 2
    top = (resized.height - target_height) // 2
    cropped = resized.crop((left, top, left + target_width, top + target_height))

    if cropped.size != (target_width, target_height):
        raise RuntimeError(f"Center crop has unexpected dimensions: {cropped.size}")

    pixels_np = np.asarray(cropped, dtype=np.float32) / 255.0
    pixels = torch.from_numpy(pixels_np.copy()).unsqueeze(0)
    return original_size, resized.size, cropped.size, pixels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Reference image to preprocess")
    parser.add_argument("--width", type=int, required=True, help="Requested output width (multiple of 32)")
    parser.add_argument("--height", type=int, required=True, help="Requested output height (multiple of 32)")
    parser.add_argument("--vae", type=Path, default=VIDEO_VAE, help="Video VAE checkpoint path")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Reference image not found: {args.image}")
    if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
        parser.error("Width and height must both be positive multiples of 32 (minimum 32).")
    if not args.vae.is_file():
        parser.error(f"Video VAE checkpoint not found: {args.vae}")

    started = time.perf_counter()
    vae = None
    stage = "preprocess"
    dimensions = {}
    try:
        original_size, resized_size, cropped_size, pixels = preprocess_reference_image(
            args.image, args.width, args.height
        )
        dimensions = {
            "original_rgb": list(original_size),
            "resized_cover": list(resized_size),
            "center_crop": list(cropped_size),
        }

        stage = "vae_load"
        vae = StandaloneVideoVAE(str(args.vae))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        stage = "vae_encode"
        latent = vae.encode(pixels)
        finite = bool(torch.isfinite(latent).all().item())
        expected_spatial = (args.height // 32, args.width // 32)
        if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[1] != 128:
            raise RuntimeError(f"Unexpected encoded latent shape: {tuple(latent.shape)}")
        if tuple(latent.shape[-2:]) != expected_spatial:
            raise RuntimeError(
                f"Latent spatial geometry {tuple(latent.shape[-2:])} does not match "
                f"requested image geometry {expected_spatial}"
            )
        if latent.shape[2] != 1:
            raise RuntimeError(
                f"Single-image encode should produce one temporal latent, got {latent.shape[2]}"
            )
        if not finite:
            raise RuntimeError("Encoded latent contains NaN or Inf values.")

        encoder_cpu = all(
            parameter.device.type == "cpu"
            for parameter in vae.model.encoder.parameters()
        )
        if not encoder_cpu:
            raise RuntimeError("Video VAE encoder was not offloaded to CPU after encode.")

        peak_cuda_mb = (
            round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            if torch.cuda.is_available() else None
        )
        result = {
            "status": "ok",
            "test": "i2v_resize_crop_encode",
            "resampler": "scalerack.magic_kernel_sharp",
            "version": 2021,
            "source_image": str(args.image),
            "original_rgb": list(original_size),
            "resized_cover": list(resized_size),
            "center_crop": list(cropped_size),
            "latent_shape": list(latent.shape),
            "latent_finite": finite,
            "encoder_cpu_after_encode": encoder_cpu,
            "peak_cuda_allocated_mb": peak_cuda_mb,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        print(json.dumps(result, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "i2v_resize_crop_encode",
            "stage": stage,
            "dimensions": dimensions,
            "error": f"{type(exc).__name__}: {exc}",
        }, separators=(",", ":")))
        return 1
    finally:
        if vae is not None:
            vae.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
