#!/usr/bin/env python
"""Inspect LTX-2.3 VAE checkpoint metadata without loading tensor payloads."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safetensors import safe_open
from management.settings import VIDEO_VAE, AUDIO_VAE

_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}


def inspect(path: Path, kind: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{kind.lower()}_vae_checkpoint_not_found:{path}")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        raw_config = metadata.get("config")
        if not raw_config:
            raise ValueError(f"{kind.lower()}_vae_config_metadata_missing")
        config = json.loads(raw_config) if isinstance(raw_config, str) else raw_config
        if kind == "video":
            component_config = config.get("vae", config)
            prefixes = ("encoder.", "decoder.", "per_channel_statistics.")
        else:
            component_config = {
                "audio_vae": config.get("audio_vae"),
                "vocoder": config.get("vocoder"),
            }
            prefixes = ("audio_vae.", "vocoder.")

        dtype_counts = Counter()
        prefix_counts = Counter()
        largest = []
        tensor_count = 0
        total_bytes = 0
        for key in f.keys():
            view = f.get_slice(key)
            shape = tuple(view.get_shape())
            dtype = str(view.get_dtype()).replace("torch.", "").upper()
            elements = 1
            for dim in shape:
                elements *= int(dim)
            size = elements * _DTYPE_BYTES.get(dtype, 0)
            tensor_count += 1
            total_bytes += size
            dtype_counts[dtype] += 1
            for prefix in prefixes:
                if key.startswith(prefix):
                    prefix_counts[prefix.rstrip(".")] += 1
                    break
            largest.append((size, key, shape, dtype))

        largest.sort(reverse=True)
        return {
            "checkpoint": path.name,
            "kind": kind,
            "tensor_count": tensor_count,
            "stored_tensor_bytes_estimate": total_bytes,
            "dtype_counts": dict(sorted(dtype_counts.items())),
            "component_tensor_counts": dict(sorted(prefix_counts.items())),
            "largest_tensors": [
                {"name": key, "shape": list(shape), "dtype": dtype, "bytes": size}
                for size, key, shape, dtype in largest[:8]
            ],
            "config": component_config,
        }


def main() -> int:
    try:
        result = {
            "status": "ok",
            "test": "vae_metadata",
            "video": inspect(VIDEO_VAE, "video"),
            "audio": inspect(AUDIO_VAE, "audio"),
        }
        print(json.dumps(result, separators=(",", ":"), default=str))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "vae_metadata",
            "error": type(exc).__name__,
            "detail": str(exc)[:400],
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
