#!/usr/bin/env python
"""Cycle representative GGUF blocks through CUDA one block at a time. JSON-only."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
import sys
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


def trim_process_working_set():
    if os.name != 'nt':
        return False
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL
    if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    return True


def stage_block(reader, block_id: int, safety_bytes: int) -> dict:
    selected = []
    for tensor in reader.tensors:
        match = BLOCK_RE.search(str(tensor.name))
        if match and int(match.group(1)) == block_id:
            selected.append(tensor)
    if not selected:
        raise RuntimeError(f"block_not_found:{block_id}")

    staged = []
    source_bytes = 0
    gpu_bytes = 0
    counts = {}
    for tensor in selected:
        name = str(tensor.name)
        kind = str(tensor.tensor_type.name)
        raw = tensor.data
        if not np.shares_memory(raw, reader.data):
            raise RuntimeError("source_not_mmap_backed:" + name)
        source_bytes += int(raw.nbytes)
        array = np.asarray(raw) if kind == "F32" else dequantize(raw, tensor.tensor_type)
        if not array.flags.writeable:
            array = np.array(array, copy=True)
        if int(array.size) != int(tensor.n_elements) or not np.isfinite(array).all():
            raise RuntimeError("tensor_validation_failed:" + name)
        cpu_tensor = torch.from_numpy(array)
        needed = int(cpu_tensor.numel() * cpu_tensor.element_size())
        free_now, _ = torch.cuda.mem_get_info()
        if needed + safety_bytes > free_now:
            raise RuntimeError("vram_safety_guard:" + name)
        gpu_tensor = cpu_tensor.to("cuda")
        staged.append(gpu_tensor)
        gpu_bytes += needed
        counts[kind] = counts.get(kind, 0) + 1
        del gpu_tensor, cpu_tensor, array
    torch.cuda.synchronize()
    checksum = sum(float(item.reshape(-1)[0].item()) for item in staged)
    return {
        "block":block_id,
        "tensor_count":len(selected),
        "type_counts":counts,
        "source_payload_bytes":source_bytes,
        "gpu_weight_bytes":gpu_bytes,
        "peak_allocated_bytes":int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes":int(torch.cuda.max_memory_reserved()),
        "free_while_staged_bytes":int(torch.cuda.mem_get_info()[0]),
        "checksum":round(checksum,6),
        "_weights":staged,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--blocks", default=",".join(str(i) for i in range(48)), help="Comma-separated block IDs; defaults to all 48 main transformer blocks")
    parser.add_argument("--trim-block", type=int, default=7)
    parser.add_argument("--safety-free-mib", type=int, default=512)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        path = Path(args.gguf)
        if not path.is_file():
            raise RuntimeError("file_not_found")
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        block_ids = [int(part.strip()) for part in args.blocks.split(",") if part.strip()]
        if not block_ids or len(set(block_ids)) != len(block_ids):
            raise RuntimeError("invalid_block_list")
        if args.trim_block <= 0:
            raise RuntimeError("trim_block_must_be_positive")

        print(json.dumps({"event":"progress","stage":"opening_gguf"},separators=(",",":")), file=sys.stderr, flush=True)
        reader = GGUFReader(str(path), "r")
        print(json.dumps({"event":"progress","stage":"gguf_opened","tensor_count":len(reader.tensors),"block_count":len(block_ids)},separators=(",",":")), file=sys.stderr, flush=True)
        torch.cuda.synchronize()
        baseline_alloc = int(torch.cuda.memory_allocated())
        baseline_reserved = int(torch.cuda.memory_reserved())
        total_vram = int(torch.cuda.mem_get_info()[1])
        safety_bytes = args.safety_free_mib * 1024 * 1024
        results = []
        max_peak_alloc = 0
        max_peak_reserved = 0
        max_gpu_weight_bytes = 0
        min_free_while_staged = total_vram
        trim_events = 0
        trim_supported = os.name == 'nt'
        for position, block_id in enumerate(block_ids, 1):
            torch.cuda.reset_peak_memory_stats()
            record = stage_block(reader, block_id, safety_bytes)
            weights = record.pop("_weights")
            torch.cuda.synchronize()
            staged_alloc = int(torch.cuda.memory_allocated())
            if staged_alloc < baseline_alloc or staged_alloc - baseline_alloc < record["gpu_weight_bytes"] - 1024*1024:
                raise RuntimeError(f"staged_allocation_mismatch:{block_id}")
            del weights
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            after_alloc = int(torch.cuda.memory_allocated())
            after_reserved = int(torch.cuda.memory_reserved())
            record["after_release_allocated_bytes"] = after_alloc
            record["after_release_reserved_bytes"] = after_reserved
            record["allocation_released"] = after_alloc <= baseline_alloc + 1024*1024
            max_peak_alloc = max(max_peak_alloc, record["peak_allocated_bytes"])
            max_peak_reserved = max(max_peak_reserved, record["peak_reserved_bytes"])
            max_gpu_weight_bytes = max(max_gpu_weight_bytes, record["gpu_weight_bytes"])
            min_free_while_staged = min(min_free_while_staged, record["free_while_staged_bytes"])
            results.append({"block":block_id,"tensor_count":record["tensor_count"],
                            "source_payload_bytes":record["source_payload_bytes"],
                            "gpu_weight_bytes":record["gpu_weight_bytes"],
                            "allocation_released":record["allocation_released"]})
            if not record["allocation_released"]:
                raise RuntimeError(f"block_release_failed:{block_id}")

            trimmed = False
            if position % args.trim_block == 0 or position == len(block_ids):
                gc.collect()
                trimmed = trim_process_working_set()
                if trimmed:
                    trim_events += 1

            print(json.dumps({
                "event":"progress",
                "completed":position,
                "total":len(block_ids),
                "block":block_id,
                "released":record["allocation_released"],
                "working_set_trimmed":trimmed,
                "elapsed_seconds":round(time.perf_counter()-started,3)
            },separators=(",",":")), file=sys.stderr, flush=True)

        print(json.dumps({
            "status":"ok",
            "test":"gguf_sequential_block_cuda_cycle",
            "block_count":len(results),
            "blocks_released":sum(1 for item in results if item["allocation_released"]),
            "max_peak_allocated_bytes":max_peak_alloc,
            "max_peak_reserved_bytes":max_peak_reserved,
            "max_gpu_weight_bytes":max_gpu_weight_bytes,
            "min_free_while_staged_bytes":min_free_while_staged,
            "cuda_total_bytes":total_vram,
            "baseline_allocated_bytes":baseline_alloc,
            "baseline_reserved_bytes":baseline_reserved,
            "all_blocks_released":all(item["allocation_released"] for item in results),
            "block_ids":block_ids,
            "working_set_trim_interval":args.trim_block,
            "working_set_trim_events":trim_events,
            "working_set_trim_supported":trim_supported,
            "elapsed_seconds":round(time.perf_counter()-started,3)
        },separators=(",",":")))
    except Exception as exc:
        print(json.dumps({"status":"error","test":"gguf_sequential_block_cuda_cycle",
                          "error":str(exc)[:240],
                          "elapsed_seconds":round(time.perf_counter()-started,3)},separators=(",",":")))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
