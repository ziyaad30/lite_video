#!/usr/bin/env python
"""Read-only GGUF architecture inventory. Emits one compact JSON object."""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    from gguf import GGUFReader
except Exception as exc:
    print(json.dumps({"status": "error", "error": "gguf_import_failed", "detail": str(exc)[:300]}))
    raise SystemExit(2)

MAIN_BLOCK_RE = re.compile(r"(?:^|\.)transformer_blocks\.(\d+)(?:\.|$)")
INNER_BLOCK_RE = re.compile(r"(?:^|\.)transformer_1d_blocks\.(\d+)(?:\.|$)")

def type_name(value):
    return str(getattr(value, "name", value))

def tensor_bytes(tensor):
    value = getattr(tensor, "n_bytes", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None

def shape_type_groups(entries):
    layout = Counter((tuple(x["shape"]), x["type"]) for x in entries)
    return [
        {"shape": list(shape), "type": qtype, "count": count}
        for (shape, qtype), count in sorted(layout.items(), key=lambda x: (x[0][1], x[0][0]))
    ]

def inspect(path: Path, detail: bool, components: bool):
    if not path.is_file():
        return {"status": "error", "error": "file_not_found", "path": str(path)}
    reader = GGUFReader(str(path), "r")
    global_types = Counter()
    main_blocks = defaultdict(list)
    outside_groups = defaultdict(list)
    inner_blocks = defaultdict(lambda: defaultdict(list))
    all_tensors = []

    for tensor in reader.tensors:
        name = str(tensor.name)
        shape = [int(x) for x in tensor.shape]
        qtype = type_name(tensor.tensor_type)
        nbytes = tensor_bytes(tensor)
        item = {"name": name, "shape": shape, "type": qtype, "stored_bytes": nbytes}
        global_types[qtype] += 1
        match = MAIN_BLOCK_RE.search(name)
        if match:
            main_blocks[int(match.group(1))].append(item)
        else:
            root = name.split(".", 1)[0]
            outside_groups[root].append(item)
            inner_match = INNER_BLOCK_RE.search(name)
            if inner_match:
                inner_blocks[root][int(inner_match.group(1))].append(item)
        if detail:
            all_tensors.append(item)

    block_ids = sorted(main_blocks)
    block_summaries = []
    reference_layout = None
    layouts_match = True
    for block_id in block_ids:
        entries = main_blocks[block_id]
        groups = shape_type_groups(entries)
        normalized = tuple((tuple(x["shape"]), x["type"], x["count"]) for x in groups)
        if reference_layout is None:
            reference_layout = normalized
        elif normalized != reference_layout:
            layouts_match = False
        type_counts = Counter(x["type"] for x in entries)
        stored = [x["stored_bytes"] for x in entries if x["stored_bytes"] is not None]
        block_summaries.append({
            "index": block_id,
            "tensor_count": len(entries),
            "type_counts": dict(sorted(type_counts.items())),
            "stored_bytes": sum(stored) if len(stored) == len(entries) else None,
        })

    selected_main_layouts = {
        str(block_id): shape_type_groups(main_blocks[block_id])
        for block_id in sorted(set(block_ids) & {0, 1, 47})
    }

    inner_summaries = {}
    for root, blocks in sorted(inner_blocks.items()):
        ids = sorted(blocks)
        reference = None
        same_layout = True
        per_block = []
        for block_id in ids:
            entries = blocks[block_id]
            groups = shape_type_groups(entries)
            signature = tuple((tuple(x["shape"]), x["type"], x["count"]) for x in groups)
            if reference is None:
                reference = signature
            elif signature != reference:
                same_layout = False
            type_counts = Counter(x["type"] for x in entries)
            stored = [x["stored_bytes"] for x in entries if x["stored_bytes"] is not None]
            per_block.append({
                "index": block_id,
                "tensor_count": len(entries),
                "type_counts": dict(sorted(type_counts.items())),
                "stored_bytes": sum(stored) if len(stored) == len(entries) else None,
            })
        inner_summaries[root] = {
            "block_count": len(ids),
            "block_ids": ids,
            "all_blocks_same_shape_type_layout": same_layout,
            "blocks": per_block,
            "block_0_shape_type_groups": shape_type_groups(blocks[ids[0]]) if ids else [],
        }

    outside_summary = []
    for root, entries in sorted(outside_groups.items()):
        type_counts = Counter(x["type"] for x in entries)
        stored = [x["stored_bytes"] for x in entries if x["stored_bytes"] is not None]
        inner_ids = sorted({
            int(m.group(1))
            for x in entries
            for m in [INNER_BLOCK_RE.search(x["name"])]
            if m
        })
        outside_summary.append({
            "prefix": root,
            "tensor_count": len(entries),
            "type_counts": dict(sorted(type_counts.items())),
            "stored_bytes": sum(stored) if len(stored) == len(entries) else None,
            "inner_block_count": len(inner_ids),
            "inner_block_ids": inner_ids[:16],
            "samples": [
                {"name": x["name"], "shape": x["shape"], "type": x["type"]}
                for x in entries[:4]
            ],
        })

    metadata_keys = sorted(str(key) for key in reader.fields.keys())
    result = {
        "status": "ok",
        "file": str(path),
        "file_size_bytes": path.stat().st_size,
        "tensor_count": len(reader.tensors),
        "tensor_types": dict(sorted(global_types.items())),
        "metadata_keys": metadata_keys,
        "main_transformer": {
            "block_count": len(block_ids),
            "first_block": block_ids[0] if block_ids else None,
            "last_block": block_ids[-1] if block_ids else None,
            "block_tensor_counts": sorted(set(len(v) for v in main_blocks.values())),
            "all_blocks_same_shape_type_layout": layouts_match,
            "blocks": block_summaries,
            "selected_block_shape_type_groups": selected_main_layouts,
        },
        "outside_main_transformer": {
            "tensor_count": sum(len(v) for v in outside_groups.values()),
            "prefix_groups": outside_summary,
            "inner_transformer_blocks": inner_summaries,
        },
    }
    if detail:
        result["all_tensors"] = all_tensors
    if components:
        result["component_inventory"] = {
            "connector_block_layouts": {
                root: [
                    {"name": x["name"], "shape": x["shape"], "type": x["type"],
                     "stored_bytes": x["stored_bytes"]}
                    for x in sorted(blocks[min(blocks)], key=lambda item: item["name"])
                ]
                for root, blocks in sorted(inner_blocks.items()) if blocks
            },
            "outside_inner_block_tensors": [
                {"name": x["name"], "shape": x["shape"], "type": x["type"],
                 "stored_bytes": x["stored_bytes"]}
                for root, entries in sorted(outside_groups.items())
                for x in sorted(entries, key=lambda item: item["name"])
                if INNER_BLOCK_RE.search(x["name"]) is None
            ],
        }
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gguf",
        nargs="?",
        default=r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf",
    )
    parser.add_argument("--detail", action="store_true", help="include every tensor; output can be very large")
    parser.add_argument("--components", action="store_true",
                        help="include connector block-0 tensor layouts and all non-inner-block tensors")
    args = parser.parse_args()
    try:
        result = inspect(Path(args.gguf), args.detail, args.components)
        print(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
        if result.get("status") != "ok":
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({"status": "error", "error": type(exc).__name__, "detail": str(exc)[:300]},
                         separators=(",", ":"), ensure_ascii=False))
        raise SystemExit(2)

if __name__ == "__main__":
    main()
