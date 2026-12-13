#!/usr/bin/env python
"""Read-only GGUF structure inspector. Prints exactly one compact JSON object."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from gguf import GGUFReader
except Exception as exc:
    print(json.dumps({"status": "error", "error": "gguf_import_failed", "detail": str(exc)}))
    raise SystemExit(2)

BLOCK_RE = re.compile(
    r"(?:^|\.)(?:transformer_blocks|blocks|layers|joint_blocks|single_blocks|double_blocks)\.(\d+)(?:\.|$)"
)


def type_name(value):
    name = getattr(value, "name", None)
    return str(name if name is not None else value)


def inspect(path: Path, detail: bool):
    if not path.is_file():
        return {"status": "error", "error": "file_not_found", "path": str(path)}

    reader = GGUFReader(str(path), "r")
    tensor_types = Counter()
    block_counts = Counter()
    block_samples = defaultdict(list)
    outside = []
    tensors = []

    for tensor in reader.tensors:
        name = str(tensor.name)
        shape = [int(x) for x in tensor.shape]
        qtype = type_name(tensor.tensor_type)
        tensor_types[qtype] += 1
        match = BLOCK_RE.search(name)
        if match:
            block_id = int(match.group(1))
            block_counts[block_id] += 1
            if len(block_samples[block_id]) < 3:
                block_samples[block_id].append(name)
        else:
            if len(outside) < 40:
                outside.append(name)
        if detail:
            tensors.append({"name": name, "shape": shape, "type": qtype})

    metadata_keys = sorted(str(key) for key in reader.fields.keys())
    blocks = [
        {
            "index": int(index),
            "tensor_count": int(block_counts[index]),
            "sample_tensors": block_samples[index],
        }
        for index in sorted(block_counts)
    ]

    result = {
        "status": "ok",
        "file": str(path),
        "file_size_bytes": path.stat().st_size,
        "tensor_count": len(reader.tensors),
        "metadata_key_count": len(metadata_keys),
        "metadata_keys": metadata_keys,
        "tensor_types": dict(sorted(tensor_types.items())),
        "detected_block_count": len(block_counts),
        "blocks": blocks,
        "outside_block_sample": outside,
    }
    if detail:
        result["tensors"] = tensors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gguf",
        nargs="?",
        default=r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf",
        help="GGUF checkpoint path",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="include every tensor name, shape, and quantization type in JSON output",
    )
    args = parser.parse_args()
    try:
        result = inspect(Path(args.gguf), args.detail)
        print(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
        if result.get("status") != "ok":
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "error": type(exc).__name__,
            "detail": str(exc)[:500],
        }, separators=(",", ":"), ensure_ascii=False))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
