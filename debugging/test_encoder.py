#!/usr/bin/env python
"""Prompt-only Gemma encoder and 49-layer capture diagnostic."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import (
    GEMMA_GGUF,
    GEMMA_N_BATCH,
    GEMMA_N_CTX,
    GEMMA_N_GPU_LAYERS,
)
from conditioning.conditioning_v23 import (
    GEMMA_LAYERS,
    GEMMA_WIDTH,
    _capture_gemma_features,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, help="Prompt text to encode.")
    args = parser.parse_args()

    started = time.perf_counter()
    result = {
        "test": "gemma_prompt_encoder",
        "status": "error",
        "model": str(GEMMA_GGUF),
        "n_batch": GEMMA_N_BATCH,
        "n_ctx": GEMMA_N_CTX,
        "n_gpu_layers": GEMMA_N_GPU_LAYERS,
    }
    try:
        features = _capture_gemma_features(
            args.prompt,
            str(GEMMA_GGUF),
            GEMMA_N_GPU_LAYERS,
        )
        shape = list(features.shape)
        token_count = int(features.shape[1])
        expected = [1, token_count, GEMMA_LAYERS * GEMMA_WIDTH]
        if shape != expected:
            raise RuntimeError(f"Prepared Gemma feature shape {shape}; expected {expected}")
        result.update({
            "status": "ok",
            "prompt_tokens": token_count,
            "captured_layers": GEMMA_LAYERS,
            "hidden_size": GEMMA_WIDTH,
            "features_shape": shape,
            "finite": bool(__import__("torch").isfinite(features).all().item()),
        })
        del features
    except Exception as exc:
        result.update({
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        })
    result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    print(json.dumps(result, separators=(",", ":")))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
