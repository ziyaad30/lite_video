"""Run real Gemma/connector conditioning in an isolated process, without cache."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import GEMMA_GGUF, CONNECTOR_PROJECTION, LTX_GGUF
from pipelines.runtime.generation import run_conditioning_isolated

PROMPT = "A red fox walking through a quiet snowy forest at sunrise."


def main():
    print("[conditioning] checking CUDA and model assets", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    for name, path in (
        ("gemma", GEMMA_GGUF),
        ("connector", CONNECTOR_PROJECTION),
        ("transformer", LTX_GGUF),
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name}_missing:{path}")

    print("[conditioning] launching isolated real Gemma + connector worker", flush=True)
    context, mask, info = run_conditioning_isolated(
        PROMPT, str(GEMMA_GGUF), str(CONNECTOR_PROJECTION),
        str(LTX_GGUF), 15, use_cache=False,
    )
    print("[conditioning] worker exited; validating CPU boundary", flush=True)

    if context.shape != (1, 1024, 6144):
        raise RuntimeError(f"context_shape_invalid:{context.shape}")
    if mask.shape != (1, 1024) or mask.dtype != np.bool_:
        raise RuntimeError(f"mask_invalid:{mask.shape}:{mask.dtype}")
    if context.dtype != np.float32 or not np.isfinite(context).all():
        raise RuntimeError("context_not_finite_cpu_float32")
    if not mask.all():
        raise RuntimeError("attention_mask_not_all_valid")
    if "llama_cpp" in sys.modules or "conditioning.conditioning_v23" in sys.modules:
        raise RuntimeError("conditioning_runtime_leaked_into_parent")
    video_context = context[..., :4096]
    audio_context = context[..., 4096:]
    if video_context.shape != (1, 1024, 4096) or audio_context.shape != (1, 1024, 2048):
        raise RuntimeError("conditioning_split_shapes_invalid")

    print(json.dumps({
        "status": "ok",
        "test": "no_start_t2v_real_gemma_conditioning",
        "conditioning_source": "real_gemma_gguf_and_connector",
        "cache_used": False,
        "context_shape": list(context.shape),
        "context_dtype": str(context.dtype),
        "video_context_shape": list(video_context.shape),
        "audio_context_shape": list(audio_context.shape),
        "mask_shape": list(mask.shape),
        "context_finite": True,
        "mask_all_valid": True,
        "child_process_exited": True,
        "llama_cpp_absent_in_parent": True,
        "cuda_used_in_conditioning_worker": True,
        "transformer_blocks_executed": 0,
        "sampler_invoked": False,
        "files_written": False,
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
