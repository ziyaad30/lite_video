#!/usr/bin/env python
"""Reusable, low-memory LTX-2.3 LoRA inventory and GGUF compatibility check.

Reads LoRA tensor headers/shapes and scalar alpha values only. It does not
materialize A/B matrices, load base GGUF payloads, or use CUDA.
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

from management.settings import LORA, LTX_GGUF

A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"
ALPHA_SUFFIX = ".alpha"


def inspect(path: Path, gguf_path: Path, limit: int) -> dict:
    from safetensors import safe_open
    from gguf import GGUFReader

    if not path.is_file():
        raise FileNotFoundError(str(path))
    if not gguf_path.is_file():
        raise FileNotFoundError(str(gguf_path))

    shapes = {}
    alphas = {}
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
            dtypes[str(view.get_dtype())] += 1
            prefixes[key.split(".", 1)[0]] += 1
            if key.endswith(ALPHA_SUFFIX):
                value = handle.get_tensor(key).reshape(-1)
                if value.numel() == 1:
                    alphas[key[:-len(ALPHA_SUFFIX)]] = float(value[0].item())
            else:
                shapes[key] = shape
            if len(sample) < limit:
                sample.append({"name": key, "shape": shape, "dtype": str(view.get_dtype())})

    modules = {}
    for key, shape in shapes.items():
        for suffix, field in ((A_SUFFIX, "A"), (B_SUFFIX, "B")):
            if key.endswith(suffix):
                modules.setdefault(key[:-len(suffix)], {})[field] = shape
                break

    ranks = []
    incompatible_pairs = []
    missing_pairs = []
    block_counts = Counter()
    projection_counts = Counter()
    for stem, parts in modules.items():
        match = re.search(r"transformer_blocks\.(\d+)\.", stem)
        if match:
            block_counts[int(match.group(1))] += 1
        projection = stem.split("transformer_blocks.", 1)[-1]
        projection = re.sub(r"^\d+\.", "", projection)
        projection_counts[projection] += 1
        a, b = parts.get("A"), parts.get("B")
        if a is None or b is None:
            missing_pairs.append(stem)
        elif len(a) != 2 or len(b) != 2 or a[0] != b[1]:
            incompatible_pairs.append({"module": stem, "A": a, "B": b})
        else:
            ranks.append(a[0])

    reader = GGUFReader(str(gguf_path), "r")
    base_tensors = {}
    for tensor in reader.tensors:
        name = str(tensor.name)
        base_tensors[name] = tuple(reversed([int(x) for x in tensor.shape]))

    matched = 0
    shape_matched = 0
    missing_targets = []
    shape_mismatches = []
    for stem, parts in modules.items():
        base_name = stem.removeprefix("diffusion_model.") + ".weight"
        base_shape = base_tensors.get(base_name)
        if base_shape is None:
            if len(missing_targets) < 12:
                missing_targets.append(base_name)
            continue
        matched += 1
        a, b = parts.get("A"), parts.get("B")
        if (a is not None and b is not None and len(a) == 2 and len(b) == 2
                and base_shape == (b[0], a[1])):
            shape_matched += 1
        elif len(shape_mismatches) < 12:
            shape_mismatches.append({
                "target": base_name, "base_shape": list(base_shape),
                "A": a, "B": b,
            })

    alpha_values = list(alphas.values())
    alpha_summary = None
    if alpha_values:
        alpha_summary = {
            "count": len(alpha_values),
            "min": min(alpha_values),
            "median": median(alpha_values),
            "max": max(alpha_values),
            "distinct": dict(sorted(Counter(alpha_values).items())),
        }

    block_ids = sorted(block_counts)
    return {
        "status": "ok",
        "test": "lora_gguf_compatibility",
        "lora_path": str(path),
        "gguf_path": str(gguf_path),
        "lora_file_bytes": path.stat().st_size,
        "tensor_count": len(keys),
        "adapter_module_count": len(modules),
        "paired_matrix_count": len(ranks),
        "missing_pairs": len(missing_pairs),
        "incompatible_pairs": incompatible_pairs[:8],
        "rank_summary": {
            "min": min(ranks), "median": median(ranks), "max": max(ranks),
            "distinct_count": len(set(ranks)),
        } if ranks else None,
        "alpha_summary": alpha_summary,
        "gguf_target_matches": matched,
        "gguf_shape_matches": shape_matched,
        "gguf_targets_missing_sample": missing_targets,
        "gguf_shape_mismatch_sample": shape_mismatches,
        "transformer_block_count": len(block_ids),
        "transformer_block_range": [block_ids[0], block_ids[-1]] if block_ids else None,
        "adapter_modules_per_block": dict(sorted(block_counts.items())),
        "projection_counts": dict(projection_counts),
        "metadata": metadata,
        "dtype_counts": dict(dtypes),
        "key_prefix_counts": dict(prefixes),
        "sample": sample,
        "adapter_matrices_loaded": False,
        "base_gguf_weights_loaded": False,
        "cuda_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora", type=Path, default=LORA)
    parser.add_argument("--gguf", type=Path, default=LTX_GGUF)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or greater")
    try:
        result = inspect(args.lora, args.gguf, args.limit)
        print(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "lora_gguf_compatibility",
            "error": type(exc).__name__,
            "detail": str(exc)[:240],
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
