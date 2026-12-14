"""CPU-only real-checkpoint test of the reusable LoRA projection hook.

Loads one validated adapter pair and its matching real GGUF projection. It
compares the normal projection with the LoRA-enabled projection; no CUDA or
full transformer loading is used.
"""
from __future__ import annotations

import json
import re

import torch
from gguf import GGUFReader

from management.settings import LORA, LTX_GGUF
from pipelines.runtime.lora import LoRAStore
from pipelines.runtime.video_attn1 import (
    ProjectionTensors, cpu_values, index_block, linear_from_gguf,
)
from pipelines.runtime.video_audio_ffn import index_ffn


MODULES = (
    "attn1", "attn2", "audio_attn1", "audio_attn2",
    "audio_to_video_attn", "video_to_audio_attn", "ff", "audio_ff",
)


def main() -> None:
    result = {
        "status": "error",
        "test": "reusable_lora_real_projection",
        "cuda_used": False,
        "full_transformer_loaded": False,
    }
    try:
        if not LORA.is_file() or not LTX_GGUF.is_file():
            raise FileNotFoundError("configured_lora_or_gguf_missing")
        with LoRAStore(LORA, 1.0) as store:
            candidates = []
            for target, parts in store.modules.items():
                match = re.match(r"diffusion_model\.transformer_blocks\.(\d+)\.(.+)", target)
                if not match or int(match.group(1)) != 14:
                    continue
                tail = match.group(2)
                module = next((name for name in MODULES
                               if tail.startswith(name + ".")), None)
                if module is None:
                    continue
                projection = tail[len(module) + 1:]
                if projection in {"to_q", "to_k", "to_v", "to_out.0",
                                  "to_gate_logits", "net.0.proj", "net.2"}:
                    candidates.append((target, module, projection, parts))
            if not candidates:
                raise RuntimeError("no_supported_block_14_lora_projection_found")
            target, module, projection, parts = sorted(candidates)[0]
            block_prefix = target.split(module + ".", 1)[0]
            block = 14
            reader = GGUFReader(str(LTX_GGUF), "r")
            if module in {"ff", "audio_ff"}:
                width = 4096 if module == "ff" else 2048
                base_tensors = index_ffn(reader, block, module, width)
            else:
                base_tensors = index_block(reader, block, module)
                base_tensors.pop("_has_gate")
            prefix = f"transformer_blocks.{block}.{module}."
            adapter_tensors = ProjectionTensors(
                base_tensors, lora_store=store, lora_prefix=prefix,
            )
            input_width = int(parts["A"][1])
            x = torch.linspace(-1.0, 1.0, steps=2 * input_width,
                               dtype=torch.float32).reshape(1, 2, input_width)
            baseline = linear_from_gguf(x, base_tensors, projection, "cpu")
            adapted = linear_from_gguf(x, adapter_tensors, projection, "cpu")
            if not bool(torch.isfinite(baseline).all() and torch.isfinite(adapted).all()):
                raise RuntimeError("projection_output_non_finite")
            difference = float(torch.linalg.vector_norm((adapted - baseline).float()).item())
            if difference <= 0.0:
                raise RuntimeError("lora_delta_did_not_change_projection_output")
            result.update({
                "status": "ok",
                "adapter_module_count": store.module_count,
                "selected_target": target,
                "projection": projection,
                "rank": int(parts["A"][0]),
                "alpha": float(store._handle.get_tensor(target + store.ALPHA_SUFFIX).reshape(-1)[0].item()),
                "scale": store.scale,
                "input_shape": list(x.shape),
                "output_shape": list(adapted.shape),
                "baseline_finite": True,
                "adapted_finite": True,
                "output_difference_norm": round(difference, 6),
            })
            del reader, x, baseline, adapted, adapter_tensors, base_tensors
    except Exception as exc:
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)[:180]
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
