"""Compare standalone I2V preprocessing with the ComfyUI Scalerack node.

Run from the repository root:
    python temp_tests\\test_i2v_preprocess_parity.py "D:\\path\\to\\reference.png"

No model weights, CUDA, output files, or ComfyUI imports are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from image_nodes.scalerack_resize import ScalerackImageResizeCrop
from pipelines.runtime.i2v_preprocess import (
    cover_dimensions,
    preprocess_reference_image,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--width", type=int, default=544)
    parser.add_argument("--height", type=int, default=256)
    args = parser.parse_args()

    try:
        if not args.image.is_file():
            raise FileNotFoundError("reference_image_not_found")
        if args.width <= 0 or args.height <= 0:
            raise ValueError("target_dimensions_must_be_positive")

        with Image.open(args.image) as opened:
            source = opened.convert("RGB")
        source_np = np.asarray(source, dtype=np.float32).copy() / 255.0
        comfy_input = torch.from_numpy(source_np).unsqueeze(0)

        comfy_output = ScalerackImageResizeCrop().resize_crop(
            comfy_input, args.width, args.height
        )[0].detach().to(device="cpu", dtype=torch.float32).contiguous()

        original_size, resized_size, crop_size, standalone_output = (
            preprocess_reference_image(args.image, args.width, args.height)
        )
        standalone_output = standalone_output.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()

        expected_resized = cover_dimensions(
            source.width, source.height, args.width, args.height
        )
        expected_shape = (1, args.height, args.width, 3)
        shape_ok = (
            tuple(comfy_output.shape) == expected_shape
            and tuple(standalone_output.shape) == expected_shape
        )
        finite_ok = bool(
            torch.isfinite(comfy_output).all().item()
            and torch.isfinite(standalone_output).all().item()
        )

        if shape_ok:
            delta = (comfy_output - standalone_output).abs()
            max_abs = float(delta.max().item())
            mean_abs = float(delta.mean().item())
        else:
            max_abs = None
            mean_abs = None

        tolerance = (1.0 / 255.0) + 1e-6
        dimensions_ok = tuple(resized_size) == expected_resized
        parity_ok = (
            shape_ok and finite_ok and dimensions_ok
            and max_abs is not None and max_abs <= tolerance
        )
        print(json.dumps({
            "status": "ok" if parity_ok else "mismatch",
            "test": "i2v_preprocess_parity",
            "image": str(args.image),
            "source_size": list(original_size),
            "target_size": [args.width, args.height],
            "scalerack_resized_size": list(resized_size),
            "expected_resized_size": list(expected_resized),
            "crop_size": list(crop_size),
            "comfy_shape": list(comfy_output.shape),
            "standalone_shape": list(standalone_output.shape),
            "finite": finite_ok,
            "max_abs_difference": max_abs,
            "mean_abs_difference": mean_abs,
            "tolerance": tolerance,
            "cuda_used": False,
            "models_loaded": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 0 if parity_ok else 1

    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "i2v_preprocess_parity",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
            "cuda_used": False,
            "models_loaded": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
