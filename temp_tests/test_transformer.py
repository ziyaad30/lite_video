"""Reusable, read-only transformer GGUF diagnostics for the Sulphur 2 branch.

Examples:
    python temp_tests/test_transformer.py
    python temp_tests/test_transformer.py --tensor patch_embedding
    python temp_tests/test_transformer.py --tensor blocks.0 --limit 40

This script inspects GGUF metadata and tensor descriptors only. It does not
materialize/dequantize tensor payloads, allocate CUDA memory, or write files.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gguf import GGUFReader
from management.settings import LTX_GGUF


def _plain(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value)


def _field_value(field):
    try:
        return _plain(field.contents())
    except Exception:
        try:
            return _plain(field.parts[field.data[0]])
        except Exception:
            return "<unavailable>"


def inspect(path: Path, needle: str | None, limit: int, show_all: bool) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF not found: {path}")

    reader = GGUFReader(str(path))
    fields = reader.fields
    metadata_keys = (
        "general.architecture",
        "general.name",
        "general.file_type",
        "general.quantization_version",
        "general.alignment",
    )
    metadata = {
        key: _field_value(fields[key]) if key in fields else None
        for key in metadata_keys
    }

    tensors = list(reader.tensors)
    type_counts = Counter(
        getattr(getattr(tensor, "tensor_type", None), "name", str(getattr(tensor, "tensor_type", "unknown")))
        for tensor in tensors
    )
    selected = [
        tensor for tensor in tensors
        if needle is None or needle.lower() in tensor.name.lower()
    ]
    if not show_all:
        selected = selected[:max(0, limit)]

    rows = []
    for tensor in selected:
        tensor_type = getattr(tensor, "tensor_type", None)
        rows.append({
            "name": tensor.name,
            "shape": [int(dim) for dim in tensor.shape],
            "gguf_type": getattr(tensor_type, "name", str(tensor_type)),
        })

    return {
        "status": "ok",
        "test": "sulphur2_gguf_descriptor_inspection",
        "path": str(path),
        "file_size_bytes": path.stat().st_size,
        "metadata": metadata,
        "tensor_count": len(tensors),
        "tensor_type_counts": dict(sorted(type_counts.items())),
        "filter": needle,
        "matched_tensor_count": sum(
            1 for tensor in tensors
            if needle is None or needle.lower() in tensor.name.lower()
        ),
        "shown_tensor_count": len(rows),
        "tensors": rows,
        "payloads_read": False,
        "cuda_used": False,
        "files_written": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only GGUF transformer inspection")
    parser.add_argument("--gguf", type=Path, default=LTX_GGUF, help="GGUF path (defaults to management.settings.LTX_GGUF)")
    parser.add_argument("--tensor", default=None, help="Show only tensor names containing this text")
    parser.add_argument("--limit", type=int, default=24, help="Maximum tensor descriptors to print (default: 24)")
    parser.add_argument("--all", action="store_true", help="Print every matching tensor descriptor")
    parser.add_argument("--block-summary", action="store_true", help="Summarize distinct transformer block indices and tensor counts without listing tensors")
    args = parser.parse_args()

    try:
        result = inspect(args.gguf, args.tensor, args.limit, args.all)
        if args.block_summary:
            reader = GGUFReader(str(args.gguf))
            counts = Counter()
            for tensor in reader.tensors:
                match = re.match(r"^transformer_blocks\\.(\\d+)\\.", tensor.name)
                if match:
                    counts[int(match.group(1))] += 1
            indices = sorted(counts)
            result["block_summary"] = {
                "block_count": len(indices),
                "block_indices": indices,
                "min_index": indices[0] if indices else None,
                "max_index": indices[-1] if indices else None,
                "tensor_counts_per_block": {str(index): counts[index] for index in indices},
            }
            result["tensors"] = []
            result["shown_tensor_count"] = 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "sulphur2_gguf_descriptor_inspection",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }, ensure_ascii=False))
        return 1

    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
