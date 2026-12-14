#!/usr/bin/env python
"""Reusable, low-memory LTX-2.3 LoRA inspection diagnostic.

Inventory mode reads safetensors headers and tensor shapes only. It does not
materialize adapter weights or load the base model / CUDA.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import LORA


A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"
ALPHA_SUFFIX = ".alpha"


def inspect(path: Path, limit: int) -> dict:
    from safetensors import safe_open

    if not path.is_file():
        raise FileNotFoundError(str(path))

    shapes = {}
    metadata = {}
    dtypes = Counter()
    prefixes = Counter()
    sample = []
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        keys = sorted(handle.keys())
        for key in keys:
            view = handle.get_slice(key)
            shape = list(view.get_shape())
            dtype = str(view.get_dtype())
            shapes[key] = shape
            prefixes[key.split(".", 1)[0]] += 1
            dtypes[dtype] += 1
            if len(sample) < limit:
                sample.append({"name": key, "shape": shape, "dtype": dtype})

    modules = {}
    for key, shape in shapes.items():
        for suffix, field in ((A_SUFFIX, "A"), (B_SUFFIX, "B"), (ALPHA_SUFFIX, "alpha")):
            if key.endswith(suffix):
                stem = key[:-len(suffix)]
                modules.setdefault(stem, {})[field] = shape
                break

    ranks = []
    compatible = 0
    incompatible = []
    block_counts = Counter()
    projection_counts = Counter()
    for stem, parts in modules.items():
        match = re.search(r"transformer_blocks\.(\d+)\.", stem)
        block = int(match.group(1)) if match else None
        projection = stem.split("transformer_blocks.", 1)[-1]
        if block is not None:
            block_counts[block] += 1
            projection = re.sub(r"^\d+\.", "", projection)
        projection_counts[projection] += 1

        a, b = parts.get("A"), parts.get("B")
        if a is not None and b is not None:
            if len(a) == 2 and len(b) == 2:
                rank = a[0]
                ranks.append(rank)
                if a[0] == b[1]:
                    compatible += 1
                else:
                    incompatible.append({"module": stem, "A": a, "B": b})
            else:
                incompatible.append({"module": stem, "A": a, "B": b})

    block_ids = sorted(block_counts)
    rank_summary = None
    if ranks:
        rank_summary = {
            "min": min(ranks),
            "median": median(ranks),
            "max": max(ranks),
            "distinct": dict(sorted(Counter(ranks).items())),
        }

    return {
        "status": "ok",
        "test": "lora_tensor_inventory",
        "path": str(path),
        "file_bytes": path.stat().st_size,
        "tensor_count": len(shapes),
        "adapter_module_count": len(modules),
        "paired_matrix_count": compatible,
        "incompatible_matrix_pairs": incompatible[:8],
        "modules_missing_A_or_B": sum(
            1 for parts in modules.values() if "A" not in parts or "B" not in parts
        ),
        "rank_summary": rank_summary,
        "transformer_block_count": len(block_ids),
        "transformer_block_range": [block_ids[0], block_ids[-1]] if block_ids else None,
        "adapter_modules_per_block": dict(sorted(block_counts.items())),
        "projection_counts": dict(projection_counts),
        "metadata": metadata,
        "dtype_counts": dict(dtypes),
        "key_prefix_counts": dict(prefixes),
        "sample": sample,
        "adapter_weights_loaded": False,
        "base_model_loaded": False,
        "cuda_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora", type=Path, default=LORA)
    parser.add_argument("--limit", type=int, default=0)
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
            "test": "lora_tensor_inventory",
            "error": type(exc).__name__,
            "detail": str(exc)[:240],
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
