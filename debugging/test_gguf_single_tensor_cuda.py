#!/usr/bin/env python
"""Materialize one GGUF quantized matrix on CUDA, then verify release. JSON-only."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

try:
    import numpy as np
    import torch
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
    if not torch.cuda.is_available():
        return {"status":"error","error":"cuda_unavailable"}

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

    # Default to the largest single quantized matrix in this block, not the whole block.
    tensor = max(candidates, key=lambda item: int(item.n_elements)) if tensor_name is None else candidates[0]
    raw = tensor.data
    if not np.shares_memory(raw, reader.data):
        return {"status":"error","error":"source_not_mmap_backed","tensor":str(tensor.name)}

    torch.cuda.synchronize()
    baseline_allocated = int(torch.cuda.memory_allocated())
    baseline_reserved = int(torch.cuda.memory_reserved())
    free_before, total = torch.cuda.mem_get_info()

    cpu_array = dequantize(raw, tensor.tensor_type)
    if int(cpu_array.size) != int(tensor.n_elements) or not np.isfinite(cpu_array).all():
        return {"status":"error","error":"cpu_dequant_validation_failed","tensor":str(tensor.name)}

    cpu_tensor = torch.from_numpy(cpu_array)
    gpu_tensor = cpu_tensor.to(device="cuda", non_blocking=False)
    torch.cuda.synchronize()
    peak_allocated = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    gpu_bytes = int(gpu_tensor.numel() * gpu_tensor.element_size())
    gpu_checksum = float(gpu_tensor.sum(dtype=torch.float64).item())

    del gpu_tensor
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after_release_allocated = int(torch.cuda.memory_allocated())
    after_release_reserved = int(torch.cuda.memory_reserved())
    free_after, _ = torch.cuda.mem_get_info()

    released = after_release_allocated <= baseline_allocated + 1024 * 1024
    return {
        "status":"ok" if released else "error",
        "test":"gguf_single_tensor_cuda_materialize_release",
        "block":block_id,
        "tensor":str(tensor.name),
        "quant_type":str(tensor.tensor_type.name),
        "shape":[int(x) for x in cpu_array.shape],
        "cpu_dtype":str(cpu_array.dtype),
        "cpu_bytes":int(cpu_array.nbytes),
        "gpu_bytes":gpu_bytes,
        "cuda_device":torch.cuda.get_device_name(0),
        "cuda_total_bytes":int(total),
        "free_before_bytes":int(free_before),
        "free_after_bytes":int(free_after),
        "baseline_allocated_bytes":baseline_allocated,
        "baseline_reserved_bytes":baseline_reserved,
        "peak_allocated_bytes":peak_allocated,
        "peak_reserved_bytes":peak_reserved,
        "after_release_allocated_bytes":after_release_allocated,
        "after_release_reserved_bytes":after_release_reserved,
        "allocation_released":released,
        "checksum":round(gpu_checksum,6),
        "elapsed_seconds":round(time.perf_counter()-started,3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--tensor", default=None, help="Optional exact tensor name; otherwise largest quantized matrix in block")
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
