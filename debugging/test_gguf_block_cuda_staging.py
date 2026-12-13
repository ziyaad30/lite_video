#!/usr/bin/env python
"""Stage one complete GGUF transformer block on CUDA, one tensor at a time. JSON-only."""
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
    print(json.dumps({"status":"error","error":"dependency_import_failed","detail":str(exc)[:200]},separators=(",",":")))
    raise SystemExit(2)

BLOCK_RE = re.compile(r"(?:^|\.)transformer_blocks\.(\d+)(?:\.|$)")
DEFAULT_GGUF = r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf"
SUPPORTED = {"Q4_K", "Q5_K", "Q6_K"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--safety-free-mib", type=int, default=512,
                        help="Stop before a transfer if it would leave less than this much free VRAM")
    args = parser.parse_args()
    started = time.perf_counter()

    try:
        path = Path(args.gguf)
        if not path.is_file():
            raise RuntimeError("file_not_found")
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")

        reader = GGUFReader(str(path), "r")
        selected = []
        for tensor in reader.tensors:
            match = BLOCK_RE.search(str(tensor.name))
            if match and int(match.group(1)) == args.block:
                selected.append(tensor)
        if not selected:
            raise RuntimeError("block_not_found")

        torch.cuda.synchronize()
        baseline_alloc = int(torch.cuda.memory_allocated())
        baseline_reserved = int(torch.cuda.memory_reserved())
        _, total_vram = torch.cuda.mem_get_info()
        staged = []
        source_bytes = 0
        staged_bytes = 0
        max_single_tensor_bytes = 0
        quant_counts = {}
        touched = 0

        for index, tensor in enumerate(selected, 1):
            name = str(tensor.name)
            kind = str(tensor.tensor_type.name)
            raw = tensor.data
            if not np.shares_memory(raw, reader.data):
                raise RuntimeError("source_not_mmap_backed:" + name)
            source_bytes += int(raw.nbytes)

            if kind == "F32":
                array = np.asarray(raw)
            else:
                array = dequantize(raw, tensor.tensor_type)
            if int(array.size) != int(tensor.n_elements):
                raise RuntimeError("element_count_mismatch:" + name)
            if not np.isfinite(array).all():
                raise RuntimeError("non_finite_tensor:" + name)

            # GGUF mmap-backed F32 views are read-only; Torch requires writable NumPy storage.
            if not array.flags.writeable:
                array = np.array(array, copy=True)
            cpu_tensor = torch.from_numpy(array)
            needed = int(cpu_tensor.numel() * cpu_tensor.element_size())
            free_now, _ = torch.cuda.mem_get_info()
            if needed + args.safety_free_mib * 1024 * 1024 > free_now:
                raise RuntimeError("vram_safety_guard_before_transfer:" + name)
            gpu_tensor = cpu_tensor.to(device="cuda", non_blocking=False)
            staged.append(gpu_tensor)
            staged_bytes += needed
            max_single_tensor_bytes = max(max_single_tensor_bytes, needed)
            quant_counts[kind] = quant_counts.get(kind, 0) + 1
            touched += 1
            del gpu_tensor, cpu_tensor, array

        torch.cuda.synchronize()
        peak_alloc = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        free_after_stage, _ = torch.cuda.mem_get_info()
        checksum = 0.0
        for value in staged:
            checksum += float(value.reshape(-1)[0].item())
        # The loop variable otherwise keeps the final GPU tensor alive.
        del value
        del staged
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        after_alloc = int(torch.cuda.memory_allocated())
        after_reserved = int(torch.cuda.memory_reserved())
        free_after_release, _ = torch.cuda.mem_get_info()
        released = after_alloc <= baseline_alloc + 1024 * 1024

        result = {
            "status":"ok" if released else "error",
            "test":"gguf_single_block_sequential_cuda_staging",
            "block":args.block,
            "tensor_count":len(selected),
            "tensors_staged":touched,
            "type_counts":quant_counts,
            "source_payload_bytes":source_bytes,
            "dequantized_gpu_bytes":staged_bytes,
            "largest_single_tensor_gpu_bytes":max_single_tensor_bytes,
            "cuda_total_bytes":total_vram,
            "baseline_allocated_bytes":baseline_alloc,
            "baseline_reserved_bytes":baseline_reserved,
            "peak_allocated_bytes":peak_alloc,
            "peak_reserved_bytes":peak_reserved,
            "free_after_stage_bytes":int(free_after_stage),
            "after_release_allocated_bytes":after_alloc,
            "after_release_reserved_bytes":after_reserved,
            "free_after_release_bytes":int(free_after_release),
            "allocation_released":released,
            "checksum":round(checksum,6),
            "elapsed_seconds":round(time.perf_counter()-started,3)
        }
        print(json.dumps(result,separators=(",",":")))
        if not released:
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({"status":"error","test":"gguf_single_block_sequential_cuda_staging",
                          "error":str(exc)[:240],
                          "elapsed_seconds":round(time.perf_counter()-started,3)},separators=(",",":")))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
