"""Inventory the real GGUF final output heads needed for one denoising step.

Metadata-only: no tensor dequantization, CUDA allocation, model loading, or writes.
"""
from __future__ import annotations

import json
from pathlib import Path

from gguf import GGUFReader

from management.settings import LTX_GGUF


def main() -> int:
    path = Path(LTX_GGUF)
    if not path.is_file():
        print(json.dumps({"status":"error","test":"transformer_output_head_inventory","error":"gguf_not_found"},separators=(",",":")))
        return 1

    reader = GGUFReader(str(path), "r")
    entries = []
    for tensor in reader.tensors:
        name = str(tensor.name)
        if any(token in name for token in ("norm_out", "proj_out", "scale_shift_table")):
            entries.append({
                "name": name,
                "shape": list(reversed([int(x) for x in tensor.shape])),
                "type": str(tensor.tensor_type.name),
                "stored_bytes": int(tensor.n_bytes),
            })

    video = [x for x in entries if not x["name"].startswith("audio_")]
    audio = [x for x in entries if x["name"].startswith("audio_")]
    result = {
        "status": "ok" if entries else "error",
        "test": "transformer_output_head_inventory",
        "real_gguf_weights": True,
        "metadata_only": True,
        "video_head_tensors": video,
        "audio_head_tensors": audio,
        "tensor_count": len(entries),
    }
    del reader
    print(json.dumps(result, separators=(",", ":")))
    return 0 if entries else 1


if __name__ == "__main__":
    raise SystemExit(main())
