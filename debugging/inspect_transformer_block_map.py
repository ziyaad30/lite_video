#!/usr/bin/env python
"""Inspect one main transformer block's GGUF parameter map; metadata only."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
    from gguf import GGUFReader
except Exception as exc:
    print(json.dumps({"status":"error","error":"dependency_import_failed","detail":str(exc)[:160]},separators=(",",":")))
    raise SystemExit(2)

BLOCK_RE = re.compile(r"(?:^|\\.)transformer_blocks\\.(\\d+)(?:\\.|$)")
DEFAULT_GGUF = r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf"


def inspect(path: Path, block_id: int) -> dict:
    if not path.is_file():
        return {"status":"error","error":"file_not_found"}
    started = time.perf_counter()
    print(json.dumps({"event":"progress","stage":"opening_gguf"},separators=(",",":")),file=sys.stderr,flush=True)
    reader = GGUFReader(str(path),"r")
    print(json.dumps({"event":"progress","stage":"gguf_opened","tensor_count":len(reader.tensors)},separators=(",",":")),file=sys.stderr,flush=True)

    modules = defaultdict(list)
    type_counts = Counter()
    source_bytes = 0
    mmap_count = 0
    for tensor in reader.tensors:
        name = str(tensor.name)
        match = BLOCK_RE.search(name)
        if not match or int(match.group(1)) != block_id:
            continue
        relative = name[match.end():]
        parts = relative.split(".")
        module = parts[0] if len(parts) > 1 else relative
        raw = tensor.data
        backed = bool(np.shares_memory(raw, reader.data))
        mmap_count += int(backed)
        nbytes = int(raw.nbytes)
        source_bytes += nbytes
        qtype = str(tensor.tensor_type.name)
        type_counts[qtype] += 1
        modules[module].append({
            "parameter":".".join(parts[1:]) if len(parts)>1 else "",
            "shape":[int(x) for x in tensor.shape],
            "type":qtype,
            "stored_bytes":nbytes,
            "mmap":backed,
        })

    count = sum(len(items) for items in modules.values())
    if not count:
        return {"status":"error","error":"block_not_found","block":block_id}
    return {
        "status":"ok",
        "test":"gguf_transformer_block_parameter_map",
        "block":block_id,
        "tensor_count":count,
        "module_count":len(modules),
        "type_counts":dict(sorted(type_counts.items())),
        "stored_payload_bytes":source_bytes,
        "mmap_backed_tensors":mmap_count,
        "all_payloads_mmap_backed":mmap_count==count,
        "modules":{
            key:sorted(items,key=lambda x:x["parameter"])
            for key,items in sorted(modules.items())
        },
        "elapsed_seconds":round(time.perf_counter()-started,3),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf",nargs="?",default=DEFAULT_GGUF)
    parser.add_argument("--block",type=int,default=1)
    args=parser.parse_args()
    try:
        result=inspect(Path(args.gguf),args.block)
        print(json.dumps(result,separators=(",",":"),ensure_ascii=False))
        if result.get("status")!="ok":
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({"status":"error","error":type(exc).__name__,"detail":str(exc)[:180]},separators=(",",":")))
        raise SystemExit(2)


if __name__=="__main__":
    main()
