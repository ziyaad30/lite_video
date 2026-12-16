"""Real-weight no-start T2V latent-to-token and patchify projection test."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from gguf import GGUFReader
from management.settings import LTX_GGUF, VIDEO_VAE, AUDIO_VAE
from pipelines.runtime.inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from pipelines.runtime.t2v_latent_init import initialize_t2v_noise
from pipelines.runtime.transformer_input_projection import project, tensor_index


FRAMES, FPS, WIDTH, HEIGHT = 97, 24.0, 544, 256


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    vg = checkpoint_config(VIDEO_VAE, "video")
    ag = checkpoint_config(AUDIO_VAE, "audio")
    geometry = build_geometry(FRAMES, FPS, WIDTH, HEIGHT, vg, ag)
    video_shape = tuple(geometry["video"]["latent_shape"])
    audio_shape = tuple(geometry["audio"]["latent_shape"])
    video_latent, audio_latent, video_mask = initialize_t2v_noise(
        video_shape, audio_shape, 20261216, device, dtype
    )

    reader = GGUFReader(str(LTX_GGUF), "r")
    tensors = tensor_index(reader)
    video_tokens = video_latent.permute(0, 2, 3, 4, 1).reshape(
        video_latent.shape[0], -1, video_latent.shape[1]
    )
    audio_tokens = audio_latent.permute(0, 2, 1, 3).reshape(
        audio_latent.shape[0], audio_latent.shape[2], -1
    )
    if video_tokens.shape[1] != geometry["video"]["transformer_tokens"]:
        raise AssertionError("video_token_count_mismatch")
    if audio_tokens.shape[1] != geometry["audio"]["transformer_tokens"]:
        raise AssertionError("audio_token_count_mismatch")

    video_hidden = project(
        video_tokens, tensors["patchify_proj.weight"],
        tensors["patchify_proj.bias"], device
    )
    audio_hidden = project(
        audio_tokens, tensors["audio_patchify_proj.weight"],
        tensors["audio_patchify_proj.bias"], device
    )
    torch.cuda.synchronize(device)
    assert tuple(video_hidden.shape) == (1, video_tokens.shape[1], 4096)
    assert tuple(audio_hidden.shape) == (1, audio_tokens.shape[1], 2048)
    assert bool(torch.isfinite(video_hidden).all())
    assert bool(torch.isfinite(audio_hidden).all())
    assert bool(torch.all(video_mask == 1))
    result = {
        "status": "ok",
        "test": "no_start_t2v_real_patchify_projection",
        "frames": FRAMES,
        "fps": FPS,
        "resolution": [WIDTH, HEIGHT],
        "video_latent": list(video_shape),
        "video_tokens": list(video_tokens.shape),
        "video_hidden": list(video_hidden.shape),
        "audio_latent": list(audio_shape),
        "audio_tokens": list(audio_tokens.shape),
        "audio_hidden": list(audio_hidden.shape),
        "dtype": str(dtype),
        "finite": True,
        "video_mask_all_ones": True,
        "real_gguf_weights": True,
        "transformer_blocks_loaded": False,
        "sampler_invoked": False,
        "cuda_used": True,
        "comfyui_imports": any(n == "comfy" or n.startswith("comfy.") for n in sys.modules),
        "files_written": False,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)),
    }
    print(json.dumps(result, separators=(",", ":")))
    del video_latent, audio_latent, video_mask, video_tokens, audio_tokens
    del video_hidden, audio_hidden, tensors, reader
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
