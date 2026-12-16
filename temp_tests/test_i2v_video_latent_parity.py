"""CPU-only parity test for LTXVImgToVideoInplace latent construction.

Run from the repository root:
    python temp_tests\\test_i2v_video_latent_parity.py

The reference below reproduces the upstream node's tensor operations without
importing ComfyUI or any custom-node package. A synthetic encoded latent keeps
this test independent of VAE weights, CUDA, and image files.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.runtime.i2v_latents import build_i2v_conditioning_latent


def reference_node(empty_latent: torch.Tensor, encoded: torch.Tensor, strength: float):
    # LTXVImgToVideoInplace: clone samples, overwrite initial encoded frames,
    # then set the corresponding noise-mask entries to 1 - strength.
    samples = empty_latent["samples"].clone()
    samples[:, :, :encoded.shape[2]] = encoded
    mask = torch.ones(
        (samples.shape[0], 1, samples.shape[2], 1, 1),
        dtype=torch.float32,
        device=samples.device,
    )
    mask[:, :, :encoded.shape[2]] = 1.0 - strength
    return {"samples": samples, "noise_mask": mask}


def main() -> int:
    try:
        # 97 output frames -> 13 temporal latent frames; 544x256 -> 17x8.
        shape = (1, 128, 13, 8, 17)
        empty = {"samples": torch.zeros(shape, dtype=torch.float32)}
        encoded = torch.linspace(
            -1.0, 1.0, steps=128 * 8 * 17, dtype=torch.float32
        ).reshape(1, 128, 1, 8, 17)
        strength = 1.0

        reference = reference_node(empty, encoded, strength)
        standalone = build_i2v_conditioning_latent(
            empty["samples"], encoded, strength
        )
        samples_equal = torch.equal(reference["samples"], standalone["samples"])
        mask_equal = torch.equal(reference["noise_mask"], standalone["noise_mask"])
        finite = bool(
            torch.isfinite(standalone["samples"]).all().item()
            and torch.isfinite(standalone["noise_mask"]).all().item()
        )
        mask_values = sorted(float(x) for x in standalone["noise_mask"].unique())
        result_ok = (
            samples_equal and mask_equal and finite
            and tuple(standalone["samples"].shape) == shape
            and tuple(standalone["noise_mask"].shape) == (1, 1, 13, 1, 1)
            and mask_values == [0.0, 1.0]
            and torch.equal(standalone["samples"][:, :, 0:1], encoded)
            and torch.count_nonzero(standalone["samples"][:, :, 1:]).item() == 0
        )
        print(json.dumps({
            "status": "ok" if result_ok else "mismatch",
            "test": "i2v_video_latent_parity",
            "video_latent_shape": list(standalone["samples"].shape),
            "noise_mask_shape": list(standalone["noise_mask"].shape),
            "noise_mask_values": mask_values,
            "samples_equal": samples_equal,
            "mask_equal": mask_equal,
            "finite": finite,
            "strength": strength,
            "comfyui_imports": False,
            "models_loaded": False,
            "cuda_used": False,
            "files_written": False,
        }, separators=(",", ":"), sort_keys=True))
        return 0 if result_ok else 1
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "i2v_video_latent_parity",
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
