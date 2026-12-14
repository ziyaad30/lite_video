"""Universal ComfyUI-compatible LTX-2.3 LoRA diagnostic.

Inspects a LoRA safetensors file against the configured LTX-2.3 GGUF:
- recognizes common ComfyUI/PEFT/Diffusers LoRA matrix-key conventions;
- maps common target prefixes to real transformer weight names;
- validates every matched down/up pair against GGUF tensor dimensions;
- performs one CPU numerical projection test using a real dequantized GGUF weight.

This is a diagnostic only. It does not modify model files, merge weights, load
the full transformer, use CUDA, or generate media.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from gguf import GGUFReader
from safetensors import safe_open

from management.settings import LORA as DEFAULT_LORA, LTX_GGUF as DEFAULT_GGUF
from pipelines.runtime.video_attn1 import cpu_values


# Each entry is (down suffix, up suffix). Down is [rank, in], up is [out, rank].
PAIR_FORMATS = (
    (".lora_A.weight", ".lora_B.weight"),             # PEFT / Kohya-style A/B
    (".lora_down.weight", ".lora_up.weight"),         # ComfyUI native
    (".lora.down.weight", ".lora.up.weight"),         # Diffusers
    ("_lora.down.weight", "_lora.up.weight"),         # Diffusers processor
    (".lora_linear_layer.down.weight",
     ".lora_linear_layer.up.weight"),                 # Transformers
    (".lora_A", ".lora_B"),                           # Mochi-style
)

PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "base_model.model.",
    "transformer.",
    "unet.",
    "model.",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect and numerically test a ComfyUI-compatible LTX-2.3 LoRA."
    )
    parser.add_argument("--lora", type=Path, default=DEFAULT_LORA,
                        help="LoRA .safetensors path (defaults to management.settings.LORA)")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF,
                        help="LTX-2.3 base GGUF path")
    parser.add_argument("--strength", type=float, default=1.0,
                        help="Numerical test strength; does not alter either file")
    parser.add_argument("--skip-numeric", action="store_true",
                        help="Only inspect keys and validate tensor dimensions")
    parser.add_argument("--max-report", type=int, default=12,
                        help="Maximum examples per report category")
    return parser.parse_args()


def canonical_target(raw: str, base_aliases: dict[str, str]) -> str | None:
    """Resolve a LoRA target to an exact GGUF transformer weight name."""
    candidates = [raw]
    value = raw
    for prefix in PREFIXES:
        if value.startswith(prefix):
            candidates.append(value[len(prefix):])
    if value.startswith("lora_unet_"):
        candidates.append(value[len("lora_unet_"):].replace("_", "."))
    if value.startswith("lycoris_"):
        candidates.append(value[len("lycoris_"):].replace("_", "."))
    if value.startswith("lora_unet__"):
        candidates.append(value[len("lora_unet_"):].replace("_", "."))

    for candidate in candidates:
        candidate = candidate.removesuffix(".weight")
        if candidate in base_aliases:
            return base_aliases[candidate]
    return None


def build_base_index(reader):
    """Index actual transformer linear weights and their logical shapes."""
    aliases: dict[str, str] = {}
    tensors = {}
    for tensor in reader.tensors:
        name = str(tensor.name)
        if not name.startswith("transformer_blocks.") or not name.endswith(".weight"):
            continue
        logical = name[:-len(".weight")]
        # GGUF dimensions are stored in the reverse order from torch tensors.
        shape = tuple(reversed(tuple(int(v) for v in tensor.shape)))
        if len(shape) != 2:
            continue
        tensors[logical] = (tensor, shape)
        aliases[logical] = logical
        aliases["diffusion_model." + logical] = logical
        aliases["transformer." + logical] = logical
        aliases["base_model.model." + logical] = logical
        aliases["model.diffusion_model." + logical] = logical
        aliases["lora_unet_" + logical.replace(".", "_")] = logical
        aliases["lycoris_" + logical.replace(".", "_")] = logical
    return aliases, tensors


def discover_pairs(handle):
    keys = set(handle.keys())
    pairs = []
    consumed = set()
    for down_suffix, up_suffix in PAIR_FORMATS:
        for key in keys:
            if not key.endswith(down_suffix):
                continue
            stem = key[:-len(down_suffix)]
            up_key = stem + up_suffix
            if up_key not in keys:
                continue
            down_shape = tuple(int(v) for v in handle.get_slice(key).get_shape())
            up_shape = tuple(int(v) for v in handle.get_slice(up_key).get_shape())
            pairs.append({
                "stem": stem,
                "down_key": key,
                "up_key": up_key,
                "down_shape": down_shape,
                "up_shape": up_shape,
                "format": down_suffix + " / " + up_suffix,
            })
            consumed.add(key)
            consumed.add(up_key)
            alpha_key = stem + ".alpha"
            if alpha_key in keys:
                consumed.add(alpha_key)
            break
    # The loop above's break is intentionally avoided per suffix: adapters
    # commonly contain many layers using the same convention.
    # Re-scan all keys for every recognized suffix without early termination.
    pairs = []
    consumed = set()
    for down_suffix, up_suffix in PAIR_FORMATS:
        for key in keys:
            if not key.endswith(down_suffix):
                continue
            stem = key[:-len(down_suffix)]
            up_key = stem + up_suffix
            if up_key not in keys:
                continue
            if key in consumed or up_key in consumed:
                continue
            pairs.append({
                "stem": stem,
                "down_key": key,
                "up_key": up_key,
                "down_shape": tuple(int(v) for v in handle.get_slice(key).get_shape()),
                "up_shape": tuple(int(v) for v in handle.get_slice(up_key).get_shape()),
                "format": down_suffix + " / " + up_suffix,
            })
            consumed.update((key, up_key))
            alpha_key = stem + ".alpha"
            if alpha_key in keys:
                consumed.add(alpha_key)
    return pairs, keys, consumed


def read_alpha(handle, stem: str, keys: set[str], rank: int) -> float:
    key = stem + ".alpha"
    if key not in keys:
        return float(rank)
    try:
        value = float(handle.get_tensor(key).float().item())
        return value if math.isfinite(value) else float(rank)
    except Exception:
        return float(rank)


def main():
    args = parse_args()
    result = {
        "status": "error",
        "test": "universal_ltx23_lora",
        "lora": str(args.lora),
        "base_gguf": str(args.gguf),
        "cuda_used": False,
        "full_transformer_loaded": False,
        "files_modified": False,
    }
    try:
        if not math.isfinite(args.strength):
            raise ValueError("strength_must_be_finite")
        if not args.lora.is_file():
            raise FileNotFoundError("lora_file_not_found:" + str(args.lora))
        if not args.gguf.is_file():
            raise FileNotFoundError("base_gguf_not_found:" + str(args.gguf))

        reader = GGUFReader(str(args.gguf), "r")
        aliases, base_tensors = build_base_index(reader)
        if not base_tensors:
            raise RuntimeError("no_2d_transformer_block_weights_found_in_gguf")

        with safe_open(str(args.lora), framework="pt", device="cpu") as handle:
            pairs, keys, consumed = discover_pairs(handle)
            if not pairs:
                raise RuntimeError("no_supported_lora_matrix_pairs_found")

            matched = []
            unmatched = []
            mismatches = []
            for pair in pairs:
                target = canonical_target(pair["stem"], aliases)
                if target is None:
                    unmatched.append(pair["stem"])
                    continue
                _, base_shape = base_tensors[target]
                down_shape = pair["down_shape"]
                up_shape = pair["up_shape"]
                reasons = []
                if len(down_shape) != 2 or len(up_shape) != 2:
                    reasons.append("only_2d_linear_lora_supported")
                elif down_shape[0] != up_shape[1]:
                    reasons.append("rank_mismatch")
                elif down_shape[1] != base_shape[1]:
                    reasons.append("input_width_mismatch")
                elif up_shape[0] != base_shape[0]:
                    reasons.append("output_width_mismatch")
                if reasons:
                    mismatches.append({
                        "target": target,
                        "reasons": reasons,
                        "down_shape": list(down_shape),
                        "up_shape": list(up_shape),
                        "base_shape": list(base_shape),
                    })
                else:
                    matched.append({**pair, "target": target, "base_shape": base_shape})

            if not matched:
                result.update({
                    "status": "incompatible",
                    "adapter_pair_count": len(pairs),
                    "matched_count": 0,
                    "unmatched_count": len(unmatched),
                    "shape_mismatch_count": len(mismatches),
                    "unmatched_examples": unmatched[:args.max_report],
                    "shape_mismatch_examples": mismatches[:args.max_report],
                })
                print(json.dumps(result, separators=(",", ":"), sort_keys=True))
                return 1

            numeric = None
            if not args.skip_numeric:
                # Choose the smallest real matched base matrix to minimize RAM.
                selected = min(matched, key=lambda item: math.prod(item["base_shape"]))
                base_tensor, base_shape = base_tensors[selected["target"]]
                weight = cpu_values(base_tensor).float()
                down = handle.get_tensor(selected["down_key"]).float()
                up = handle.get_tensor(selected["up_key"]).float()
                rank = int(down.shape[0])
                alpha = read_alpha(handle, selected["stem"], keys, rank)
                x = torch.linspace(
                    -1.0, 1.0, steps=2 * int(base_shape[1]), dtype=torch.float32
                ).reshape(1, 2, int(base_shape[1]))
                base_output = F.linear(x, weight)
                delta = F.linear(F.linear(x, down), up)
                delta = delta * ((alpha / rank) * args.strength)
                adapted = base_output + delta
                difference = float(torch.linalg.vector_norm(delta).item())
                if not (torch.isfinite(base_output).all()
                        and torch.isfinite(adapted).all()
                        and math.isfinite(difference)):
                    raise RuntimeError("non_finite_real_projection_result")
                if args.strength != 0.0 and difference <= 0.0:
                    raise RuntimeError("lora_delta_is_zero_on_selected_projection")
                numeric = {
                    "target": selected["target"],
                    "rank": rank,
                    "alpha": alpha,
                    "strength": args.strength,
                    "base_weight_shape": list(weight.shape),
                    "input_shape": list(x.shape),
                    "output_shape": list(adapted.shape),
                    "base_finite": True,
                    "adapted_finite": True,
                    "delta_norm": round(difference, 7),
                }
                del weight, down, up, x, base_output, delta, adapted

            unsupported = sorted(
                key for key in keys
                if any(marker in key.lower() for marker in (
                    ".hada_", ".lokr_", ".oft_", ".boft_", ".dora_scale"
                ))
            )
            result.update({
                "status": "ok" if not mismatches else "partial",
                "adapter_pair_count": len(pairs),
                "matched_count": len(matched),
                "unmatched_count": len(unmatched),
                "shape_mismatch_count": len(mismatches),
                "recognized_formats": sorted({item["format"] for item in pairs}),
                "numeric_projection_test": numeric,
                "unsupported_adapter_markers": unsupported[:args.max_report],
                "unmatched_examples": unmatched[:args.max_report],
                "shape_mismatch_examples": mismatches[:args.max_report],
                "matched_examples": [
                    {
                        "target": item["target"],
                        "rank": item["down_shape"][0],
                        "base_shape": list(item["base_shape"]),
                        "format": item["format"],
                    }
                    for item in matched[:args.max_report]
                ],
                "note": (
                    "Unmatched targets may belong to text encoders or non-transformer "
                    "components; they are not counted as LTX GGUF matches."
                ),
            })
        del reader
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
        return 0 if result["status"] == "ok" else 2
    except Exception as exc:
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)[:220]
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
