"""Exercise the exact no-start T2V noise initializer used by the runtime."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from pipelines.runtime.t2v_latent_init import initialize_t2v_noise


def main():
    video_shape = (1, 128, 13, 8, 17)
    audio_shape = (1, 8, 101, 16)
    seed = 918273
    video, audio, mask = initialize_t2v_noise(
        video_shape, audio_shape, seed, torch.device("cpu"), torch.float32
    )
    video_again, audio_again, mask_again = initialize_t2v_noise(
        video_shape, audio_shape, seed, torch.device("cpu"), torch.float32
    )
    assert tuple(video.shape) == video_shape
    assert tuple(audio.shape) == audio_shape
    assert tuple(mask.shape) == (1, 1, 13, 8, 17)
    assert video.dtype == audio.dtype == mask.dtype == torch.float32
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    assert torch.count_nonzero(video).item() > 0
    assert torch.count_nonzero(audio).item() > 0
    assert torch.all(mask == 1)
    assert torch.equal(video, video_again) and torch.equal(audio, audio_again)
    assert torch.equal(mask, mask_again)
    print(json.dumps({
        "status": "ok",
        "test": "no_start_t2v_seeded_noise_init",
        "video_shape": list(video.shape),
        "audio_shape": list(audio.shape),
        "video_mask_shape": list(mask.shape),
        "video_mask_all_ones": bool(torch.all(mask == 1)),
        "seed_reproducible": bool(torch.equal(video, video_again) and torch.equal(audio, audio_again)),
        "nonzero_noise": bool(torch.count_nonzero(video).item() and torch.count_nonzero(audio).item()),
        "device": str(video.device),
        "dtype": str(video.dtype),
        "cuda_used": False,
        "files_written": False,
        "comfyui_imports": any(name == "comfy" or name.startswith("comfy.") for name in sys.modules),
    }))


if __name__ == "__main__":
    main()
