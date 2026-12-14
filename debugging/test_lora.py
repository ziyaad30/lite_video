#!/usr/bin/env python
"""Reusable, low-memory LTX-2.3 LoRA inspection diagnostic.

Stage 1 only inspects safetensors metadata, tensor names and shapes. It does
not load adapter tensors, the base GGUF, or any model weights into RAM/VRAM.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import LORA


def inspect(path: Path, limit: int) -> dict:
    from safetensors import safe_open

    if not path.is_file():
        raise FileNotFoundError(str(path))

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        keys = sorted(handle.keys())
        entries = []
        prefixes = Counter()
        dtypes = Counter()
        for key in keys:
            view = handle.get_slice(key)
            shape = list(view.get_shape())
            dtype = str(view.get_dtype())
            prefixes[key.split(".", 1)[0]] += 1
            dtypes[dtype] += 1
            if len(entries) < limit:
                entries.append({"name": key, "shape": shape, "dtype": dtype})

    return {
        "status": "ok",
        "test": "lora_safetensors_metadata",
        "path": str(path),
        "file_bytes": path.stat().st_size,
        "tensor_count": len(keys),
        "metadata": metadata,
        "dtype_counts": dict(dtypes),
        "key_prefix_counts": dict(prefixes),
        "sample": entries,
        "weights_loaded": False,
        "base_model_loaded": False,
        "cuda_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora", type=Path, default=LORA)
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or greater")
    try:
        result = inspect(args.lora, args.limit)
        print(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "lora_safetensors_metadata",
            "error": type(exc).__name__,
            "detail": str(exc)[:240],
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
