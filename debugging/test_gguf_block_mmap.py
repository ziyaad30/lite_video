#!/usr/bin/env python
"""Probe one GGUF transformer block's mmap-backed payload access. JSON-only output."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

try:
    import numpy as np
    from gguf import GGUFReader
except Exception as exc:
    print(json.dumps({"status":"error","error":"dependency_import_failed","detail":str(exc)[:240]},separators=(",",":")))
    raise SystemExit(2)

BLOCK_RE = re.compile(r"(?:^|\\.)transformer_blocks\\.(\\d+)(?:\\.|$)")
DEFAULT_GGUF = r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf"


def probe(path: Path, block_id: int, expected_tensors: int | None) -> dict:
    if not path.is_file():
        return {"status":"error","error":"file_not_found","path":str(path)}

    started = time.perf_counter()
    reader = GGUFReader(str(path), "r")
    selected = []
    for tensor in reader.tensors:
        match = BLOCK_RE.search(str(tensor.name))
        if match and int(match.group(1)) == block_id:
            selected.append(tensor)

    if not selected:
        return {"status":"error","error":"block_not_found","block":block_id}

    if expected_tensors is not None and len(selected) != expected_tensors:
        return {
            "status":"error",
            "error":"unexpected_tensor_count",
            "block":block_id,
            "expected":expected_tensors,
            "actual":len(selected),
        }

    payload_bytes = 0
    touched_bytes = 0
    checksum = 0
    mmap_views = 0
    bounds_ok = True
    for tensor in selected:
        raw = tensor.data
        nbytes = int(tensor.n_bytes)
        payload_bytes += nbytes
        bounds_ok = bounds_ok and int(tensor.data_offset) >= int(reader.data_offset)
        bounds_ok = bounds_ok and int(tensor.data_offset) + nbytes <= int(reader.data.nbytes)
        if int(raw.nbytes) != nbytes:
            return {
                "status":"error",
                "error":"payload_size_mismatch",
                "block":block_id,
                "tensor":str(tensor.name),
                "metadata_bytes":nbytes,
                "array_bytes":int(raw.nbytes),
            }
        is_mmap_view = bool(np.shares_memory(raw, reader.data))
        mmap_views += int(is_mmap_view)
        if not is_mmap_view:
            return {
                "status":"error",
                "error":"payload_not_mmap_backed",
                "block":block_id,
                "tensor":str(tensor.name),
            }
        # Touch every stored byte without copying/dequantizing the tensor.
        byte_view = raw.reshape(-1).view(np.uint8)
        checksum = (checksum + int(byte_view.sum(dtype=np.uint64))) & 0xFFFFFFFFFFFFFFFF
        touched_bytes += int(byte_view.nbytes)

    elapsed = time.perf_counter() - started
    return {
        "status":"ok" if bounds_ok and touched_bytes == payload_bytes else "error",
        "test":"gguf_single_block_mmap_payload",
        "block":block_id,
        "tensor_count":len(selected),
        "payload_bytes":payload_bytes,
        "payload_bytes_touched":touched_bytes,
        "mmap_backed_tensors":mmap_views,
        "bounds_ok":bounds_ok,
        "copied_payload_bytes":0,
        "dequantized":False,
        "gpu_used":False,
        "checksum":checksum,
        "elapsed_seconds":round(elapsed,3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--expected-tensors", type=int, default=86)
    args = parser.parse_args()
    try:
        result = probe(Path(args.gguf), args.block, args.expected_tensors)
        print(json.dumps(result, separators=(",",":"), ensure_ascii=False))
        if result.get("status") != "ok":
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({"status":"error","error":type(exc).__name__,"detail":str(exc)[:240]},separators=(",",":"),ensure_ascii=False))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
