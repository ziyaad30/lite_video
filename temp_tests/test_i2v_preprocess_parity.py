"""Compare standalone PIL preprocessing with the Scalerack ndarray path.

Run from the repository root:
    python temp_tests\\test_i2v_preprocess_parity.py "D:\\path\\to\\reference.png"

This test is standalone: it imports no ComfyUI modules or custom nodes.
It reproduces the node's Scalerack ndarray operations locally as the reference.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import scalerack
from PIL import Image

# When executed as `python temp_tests\\script.py`, Python puts temp_tests/
# rather than the repository root on sys.path. Add the project root so the
# standalone package imports resolve regardless of the caller's working dir.
import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.runtime.i2v_preprocess import preprocess_reference_image


def reference_ndarray_path(source: Image.Image, target_width: int, target_height: int):
    """Self-contained reference for the Scalerack IMAGE-node resize/crop math."""
    source_np = np.asarray(source, dtype=np.float32).copy() / 255.0
    source_height, source_width, channels = source_np.shape

    scale = max(target_width / source_width, target_height / source_height)
    resized_width = max(target_width, int(math.ceil(source_width * scale)))
    resized_height = max(target_height, int(math.ceil(source_height * scale)))

    resized = scalerack.magic_kernel_sharp(
        np.ascontiguousarray(source_np, dtype=np.float32),
        width=resized_width,
        height=resized_height,
        version=2021,
    )
    resized = np.asarray(resized, dtype=np.float32)
    if resized.shape != (resized_height, resized_width, channels):
        raise RuntimeError("scalerack_returned_unexpected_image_shape")

    left = (resized_width - target_width) // 2
    top = (resized_height - target_height) // 2
    cropped = np.ascontiguousarray(
        resized[top:top + target_height, left:left + target_width]
    )
    return torch.from_numpy(cropped).unsqueeze(0).clamp_(0.0, 1.0), (resized_width, resized_height)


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

        reference_output, reference_resized = reference_ndarray_path(
            source, args.width, args.height
        )
        original_size, standalone_resized, crop_size, standalone_output = (
            preprocess_reference_image(args.image, args.width, args.height)
        )

        reference_output = reference_output.to(dtype=torch.float32).contiguous()
        standalone_output = standalone_output.to(
            device="cpu", dtype=torch.float32
        ).contiguous()

        expected_shape = (1, args.height, args.width, 3)
        shape_ok = (
            tuple(reference_output.shape) == expected_shape
            and tuple(standalone_output.shape) == expected_shape
        )
        finite_ok = bool(
            torch.isfinite(reference_output).all().item()
            and torch.isfinite(standalone_output).all().item()
        )
        if shape_ok:
            delta = (reference_output - standalone_output).abs()
            max_abs = float(delta.max().item())
            mean_abs = float(delta.mean().item())
        else:
            max_abs = mean_abs = None

        tolerance = (1.0 / 255.0) + 1e-6
        dimensions_ok = tuple(standalone_resized) == reference_resized
        parity_ok = (
            shape_ok and finite_ok and dimensions_ok
            and max_abs is not None and max_abs <= tolerance
        )
        print(json.dumps({
            "status": "ok" if parity_ok else "mismatch",
            "test": "i2v_preprocess_parity",
            "source_size": list(original_size),
            "target_size": [args.width, args.height],
            "reference_resized_size": list(reference_resized),
            "standalone_resized_size": list(standalone_resized),
            "crop_size": list(crop_size),
            "reference_shape": list(reference_output.shape),
            "standalone_shape": list(standalone_output.shape),
            "finite": finite_ok,
            "max_abs_difference": max_abs,
            "mean_abs_difference": mean_abs,
            "tolerance": tolerance,
            "comfyui_imports": False,
            "models_loaded": False,
            "cuda_used": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 0 if parity_ok else 1

    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "i2v_preprocess_parity",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
            "comfyui_imports": False,
            "models_loaded": False,
            "cuda_used": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
