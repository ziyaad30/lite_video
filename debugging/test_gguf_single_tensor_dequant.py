#!/usr/bin/env python
"""Dequantize exactly one quantized matrix from one GGUF block. JSON-only output."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

try:
    import numpy as np
    from gguf import GGUFReader
    from gguf.quants import dequantize
except Exception as exc:
    print(json.dumps({"status":"error","error":"dependency_import_failed","detail":str(exc)[:240]},separators=(",",":")))
    raise SystemExit(2)

BLOCK_RE = re.compile(r"(?:^|\.)transformer_blocks\.(\d+)(?:\.|$)")
DEFAULT_GGUF = r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf"
SUPPORTED = {"Q4_K", "Q5_K", "Q6_K"}


def run(path: Path, block_id: int, tensor_name: str | None) -> dict:
    if not path.is_file():
        return {"status":"error","error":"file_not_found","path":str(path)}

    started = time.perf_counter()
    reader = GGUFReader(str(path), "r")
    candidates = []
    for tensor in reader.tensors:
        match = BLOCK_RE.search(str(tensor.name))
        if not match or int(match.group(1)) != block_id:
            continue
        if str(tensor.tensor_type.name) not in SUPPORTED or len(tensor.shape) != 2:
            continue
        if tensor_name is not None and str(tensor.name) != tensor_name:
            continue
        candidates.append(tensor)

    if not candidates:
        return {"status":"error","error":"quantized_matrix_not_found","block":block_id,"tensor":tensor_name}

    tensor = candidates[0]
    raw = tensor.data
    if not np.shares_memory(raw, reader.data):
        return {"status":"error","error":"source_not_mmap_backed","tensor":str(tensor.name)}

    source_bytes = int(raw.nbytes)
    expected_elements = int(tensor.n_elements)
    result = dequantize(raw, tensor.tensor_type)
    if int(result.size) != expected_elements:
        return {
            "status":"error",
            "error":"dequantized_element_count_mismatch",
            "tensor":str(tensor.name),
            "expected":expected_elements,
            "actual":int(result.size),
        }

    finite = bool(np.isfinite(result).all())
    checksum = float(np.sum(result, dtype=np.float64))
    elapsed = time.perf_counter() - started
    return {
        "status":"ok" if finite else "error",
        "test":"gguf_single_tensor_cpu_dequant",
        "block":block_id,
        "tensor":str(tensor.name),
        "quant_type":str(tensor.tensor_type.name),
        "source_shape":[int(x) for x in result.shape],
        "source_payload_bytes":source_bytes,
        "dequantized_elements":int(result.size),
        "dequantized_dtype":str(result.dtype),
        "dequantized_bytes":int(result.nbytes),
        "finite":finite,
        "checksum":round(checksum,6),
        "gpu_used":False,
        "elapsed_seconds":round(elapsed,3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--tensor", default=None, help="Optional exact GGUF tensor name")
    args = parser.parse_args()
    try:
        result = run(Path(args.gguf), args.block, args.tensor)
        print(json.dumps(result,separators=(",",":"),ensure_ascii=False))
        if result.get("status") != "ok":
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({"status":"error","error":type(exc).__name__,"detail":str(exc)[:240]},separators=(",",":"),ensure_ascii=False))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
