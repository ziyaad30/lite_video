"""Real-GGUF video/audio input projection smoke test at the audited T2V geometry.

Uses synthetic FP16 latent noise, real patchify projection weights, and VAE
metadata only. Does not instantiate either VAE, load transformer blocks,
allocate full model weights, or write intermediate tensors.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from management.settings import LTX_GGUF, VIDEO_VAE, AUDIO_VAE
from pipelines.runtime.inspect_t2v_latent_geometry import build_geometry, checkpoint_config


FRAMES = 73
FPS = 24.0
WIDTH = 512
HEIGHT = 288


def read_config(reader) -> dict:
    field = reader.fields.get("config")
    if field is None:
        raise RuntimeError("gguf_config_missing")
    raw = field.contents()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if not isinstance(raw, str):
        raise RuntimeError("gguf_config_not_string")
    root = json.loads(raw)
    config = root.get("transformer", {})
    if not isinstance(config, dict):
        raise RuntimeError("transformer_config_invalid")
    return config


def tensor_index(reader) -> dict:
    wanted = {
        "patchify_proj.weight",
        "patchify_proj.bias",
        "audio_patchify_proj.weight",
        "audio_patchify_proj.bias",
        "adaln_single.linear.weight",
        "audio_adaln_single.linear.weight",
    }
    found = {}
    for tensor in reader.tensors:
        name = str(tensor.name)
        if name in wanted:
            found[name] = tensor
    missing = sorted(wanted - found.keys())
    if missing:
        raise RuntimeError("missing_tensors:" + ",".join(missing))
    return found


def tensor_info(tensor) -> dict:
    return {
        "type": str(tensor.tensor_type.name),
        "shape": list(reversed([int(x) for x in tensor.shape])),
    }


def f32_tensor(tensor) -> torch.Tensor:
    """Return a finite CPU float32 tensor from any supported GGUF type."""
    raw = tensor.data
    tensor_type = str(tensor.tensor_type.name)
    array = np.asarray(raw) if tensor_type == "F32" else dequantize(raw, tensor.tensor_type)
    if int(array.size) != int(tensor.n_elements):
        raise RuntimeError("invalid_tensor_size:" + str(tensor.name))
    array = np.asarray(array, dtype=np.float32).reshape(
        tuple(reversed([int(x) for x in tensor.shape]))
    )
    if not np.isfinite(array).all():
        raise RuntimeError("non_finite_tensor:" + str(tensor.name))
    if not array.flags.writeable:
        array = np.array(array, copy=True)
    return torch.from_numpy(array)


def project(tokens: torch.Tensor, weight_tensor, bias_tensor,
            device: torch.device) -> torch.Tensor:
    weight_cpu = f32_tensor(weight_tensor)
    bias_cpu = f32_tensor(bias_tensor).reshape(-1)
    if weight_cpu.ndim != 2 or weight_cpu.shape[1] != tokens.shape[-1]:
        raise RuntimeError("input_projection_shape_mismatch")
    if bias_cpu.numel() != weight_cpu.shape[0]:
        raise RuntimeError("input_projection_bias_mismatch")
    weight_gpu = weight_cpu.to(device=device, dtype=tokens.dtype)
    bias_gpu = bias_cpu.to(device=device, dtype=tokens.dtype)
    del weight_cpu, bias_cpu
    output = F.linear(tokens, weight_gpu, bias_gpu)
    del weight_gpu, bias_gpu
    return output


@torch.inference_mode()
def main() -> int:
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        video_config = checkpoint_config(VIDEO_VAE, "video")
        audio_config = checkpoint_config(AUDIO_VAE, "audio")
        geometry = build_geometry(
            FRAMES, FPS, WIDTH, HEIGHT, video_config, audio_config
        )
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float16
        torch.manual_seed(1234)

        reader = GGUFReader(str(LTX_GGUF), "r")
        config = read_config(reader)
        tensors = tensor_index(reader)
        info = {name: tensor_info(tensor) for name, tensor in tensors.items()}

        video_expected = (4096, 128)
        audio_expected = (2048, 128)
        if tuple(info["patchify_proj.weight"]["shape"]) != video_expected:
            raise RuntimeError("video_input_weight_shape_mismatch")
        if tuple(info["audio_patchify_proj.weight"]["shape"]) != audio_expected:
            raise RuntimeError("audio_input_weight_shape_mismatch")
        if tuple(info["adaln_single.linear.weight"]["shape"]) != (36864, 4096):
            raise RuntimeError("video_adaln_output_shape_mismatch")
        if tuple(info["audio_adaln_single.linear.weight"]["shape"]) != (18432, 2048):
            raise RuntimeError("audio_adaln_output_shape_mismatch")

        video_shape = tuple(geometry["video"]["latent_shape"])
        audio_shape = tuple(geometry["audio"]["latent_shape"])
        video_latent = torch.randn(video_shape, device=device, dtype=dtype)
        audio_latent = torch.randn(audio_shape, device=device, dtype=dtype)
        video_tokens = video_latent.permute(0, 2, 3, 4, 1).reshape(
            video_latent.shape[0], -1, video_latent.shape[1]
        )
        audio_tokens = audio_latent.permute(0, 2, 1, 3).reshape(
            audio_latent.shape[0], audio_latent.shape[2], -1
        )

        video_hidden = project(
            video_tokens, tensors["patchify_proj.weight"],
            tensors["patchify_proj.bias"], device
        )
        audio_hidden = project(
            audio_tokens, tensors["audio_patchify_proj.weight"],
            tensors["audio_patchify_proj.bias"], device
        )
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(video_hidden).all() and
                      torch.isfinite(audio_hidden).all())
        if not finite:
            raise RuntimeError("non_finite_projection_output")

        result = {
            "status": "ok",
            "test": "gguf_transformer_input_projection",
            "geometry": {
                "video_latent": list(video_shape),
                "video_tokens": list(video_tokens.shape),
                "video_hidden": list(video_hidden.shape),
                "audio_latent": list(audio_shape),
                "audio_tokens": list(audio_tokens.shape),
                "audio_hidden": list(audio_hidden.shape),
            },
            "dtype": str(dtype),
            "config": {
                "timestep_scale_multiplier": config.get("timestep_scale_multiplier", 1000),
                "av_ca_timestep_scale_multiplier": config.get("av_ca_timestep_scale_multiplier", 1),
                "cross_attention_adaln": config.get("cross_attention_adaln", False),
                "use_prompt_adaln_single": config.get("use_prompt_adaln_single", True),
                "rope_type": config.get("rope_type", "split"),
            },
            "real_gguf_tensors": info,
            "finite": finite,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
        print(json.dumps(result, separators=(",", ":")))
        del video_latent, audio_latent, video_tokens, audio_tokens
        del video_hidden, audio_hidden, tensors, reader
        torch.cuda.empty_cache()
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "gguf_transformer_input_projection",
            "error_type": type(exc).__name__,
            "error": str(exc)[:220],
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
