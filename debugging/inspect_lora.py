"""Inspect a LoRA safetensors adapter without loading tensor payloads.

Reports key naming, tensor shapes, rank candidates, and A/B pairing so the
runtime can map the real adapter safely onto streamed GGUF projections.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from safetensors import safe_open

try:
    from management.settings import LORA
except Exception:
    LORA = None

PAIR_SUFFIXES = (
    ".lora_A.default.weight",
    ".lora_B.default.weight",
    ".lora_A.weight",
    ".lora_B.weight",
    ".lora_down.weight",
    ".lora_up.weight",
    ".lora.down.weight",
    ".lora.up.weight",
)
A_SUFFIXES = tuple(s for s in PAIR_SUFFIXES if any(x in s for x in ("lora_A", "lora_down", "lora.down")))
B_SUFFIXES = tuple(s for s in PAIR_SUFFIXES if any(x in s for x in ("lora_B", "lora_up", "lora.up")))


def _shape(handle, key: str) -> tuple[int, ...]:
    return tuple(int(value) for value in handle.get_slice(key).get_shape())


def inspect(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(str(path))

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = sorted(handle.keys())
        shapes = {key: _shape(handle, key) for key in keys}
        metadata = handle.metadata() or {}

    prefix_counts = Counter()
    for key in keys:
        parts = key.split(".")
        prefix_counts[".".join(parts[:2]) if len(parts) > 1 else parts[0]] += 1

    adapters: dict[str, dict[str, tuple[int, ...]]] = {}
    other_count = 0
    for key, shape in shapes.items():
        matched = False
        for suffix in A_SUFFIXES:
            if key.endswith(suffix):
                adapters.setdefault(key[:-len(suffix)], {})["A"] = shape
                matched = True
                break
        if not matched:
            for suffix in B_SUFFIXES:
                if key.endswith(suffix):
                    adapters.setdefault(key[:-len(suffix)], {})["B"] = shape
                    matched = True
                    break
        if not matched and not key.endswith(".alpha"):
            other_count += 1

    paired = []
    unmatched = []
    ranks = Counter()
    for target, pair in sorted(adapters.items()):
        if "A" in pair and "B" in pair:
            a_shape, b_shape = pair["A"], pair["B"]
            rank = a_shape[0] if len(a_shape) == 2 else None
            ranks[str(rank)] += 1
            paired.append({
                "target": target,
                "a_shape": list(a_shape),
                "b_shape": list(b_shape),
                "rank_candidate": rank,
                "dimensions_compatible": (
                    len(a_shape) == 2 and len(b_shape) == 2
                    and a_shape[0] == b_shape[1]
                ),
            })
        else:
            unmatched.append(target)

    return {
        "status": "ok",
        "test": "lora_safetensors_structure",
        "path": str(path),
        "tensor_count": len(keys),
        "metadata_keys": sorted(metadata.keys()),
        "top_level_prefix_counts": dict(sorted(prefix_counts.items())),
        "paired_adapter_count": len(paired),
        "unmatched_adapter_count": len(unmatched),
        "rank_candidates": dict(sorted(ranks.items())),
        "non_lora_tensor_count": other_count,
        "paired_targets_sample": paired[:16],
        "unmatched_targets_sample": unmatched[:8],
        "tensor_key_shape_sample": [
            {"key": key, "shape": list(shapes[key])} for key in keys[:12]
        ],
    }


def main() -> None:
    path = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path(LORA)
    try:
        result = inspect(path)
    except Exception as exc:
        result = {
            "status": "error",
            "test": "lora_safetensors_structure",
            "error_type": type(exc).__name__,
            "error": str(exc)[:180],
        }
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
