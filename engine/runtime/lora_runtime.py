from __future__ import annotations

import math
from pathlib import Path

import torch.nn.functional as F
from safetensors import safe_open


def install_lora_runtime(lora_path: Path, strength: float):
    """Apply LoRA deltas at the paired-stream GGUF projection entry points."""
    if not math.isfinite(strength):
        raise ValueError("lora_strength_must_be_finite")
    if not lora_path.is_file():
        raise FileNotFoundError(str(lora_path))

    from engine.runtime import video_block_prefix as video_block
    from engine.runtime import audio_block_prefix as audio_block
    from engine.runtime import bidirectional_av_cross_attention as av_block
    from engine.runtime import video_audio_ffn as ffn_block
    from engine.runtime.video_attn1 import linear_from_gguf as base_linear

    handle = safe_open(str(lora_path), framework="pt", device="cpu")
    handle.__enter__()
    try:
        keys = set(handle.keys())
        adapter_stems = {
            key[:-len(".lora_A.weight")] for key in keys
            if key.endswith(".lora_A.weight")
        }
        if not adapter_stems:
            raise RuntimeError("lora_adapter_targets_not_found")
        alpha = {}
        for key in keys:
            if key.endswith(".alpha"):
                try:
                    alpha[key[:-6]] = float(handle.get_tensor(key).float().item())
                except Exception:
                    pass
        applied = {}

        def lora_linear(x, tensors, stem, device):
            output = base_linear(x, tensors, stem, device)
            weight = tensors.get(stem + ".weight")
            if weight is None:
                return output
            target = str(weight.name)
            if not target.startswith("transformer_blocks."):
                return output
            adapter_stem = "diffusion_model." + target.removesuffix(".weight")
            if adapter_stem not in adapter_stems:
                return output
            a_cpu = handle.get_tensor(adapter_stem + ".lora_A.weight")
            b_cpu = handle.get_tensor(adapter_stem + ".lora_B.weight")
            rank = int(a_cpu.shape[0])
            scale = alpha.get(adapter_stem, float(rank)) / rank
            if tuple(b_cpu.shape) != (output.shape[-1], a_cpu.shape[0]):
                raise RuntimeError("lora_runtime_shape_mismatch:" + adapter_stem)
            a = a_cpu.to(device=x.device, dtype=x.dtype)
            b = b_cpu.to(device=x.device, dtype=x.dtype)
            delta = F.linear(F.linear(x, a), b) * (scale * strength)
            result = output + delta.to(output.dtype)
            applied[adapter_stem] = applied.get(adapter_stem, 0) + 1
            del a_cpu, b_cpu, a, b, delta
            return result

        modules = (video_block, audio_block, av_block, ffn_block)
        originals = [(module, module.linear_from_gguf) for module in modules]
        for module in modules:
            module.linear_from_gguf = lora_linear
        return {
            "handle": handle,
            "originals": originals,
            "applied": applied,
            "adapter_stems": adapter_stems,
            "strength": float(strength),
        }
    except Exception:
        handle.__exit__(None, None, None)
        raise


def restore_lora_runtime(state):
    if state is None:
        return
    for module, original in state["originals"]:
        module.linear_from_gguf = original
    state["handle"].__exit__(None, None, None)
