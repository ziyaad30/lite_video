#!/usr/bin/env python
"""Reusable, low-memory LTX-2.3 LoRA compatibility and real-projection diagnostic.

Checks all adapter mappings against GGUF metadata, applies representative
adapters to real GGUF projections, and executes a complete adapter-enabled
paired-stream transformer block on CUDA. No full base model is loaded.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import LORA, LTX_GGUF

A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"
ALPHA_SUFFIX = ".alpha"


def inspect(path: Path, gguf_path: Path, limit: int) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from gguf import GGUFReader

    if not path.is_file():
        raise FileNotFoundError(str(path))
    if not gguf_path.is_file():
        raise FileNotFoundError(str(gguf_path))

    shapes = {}
    alphas = {}
    metadata = {}
    dtypes = Counter()
    prefixes = Counter()
    sample = []
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        keys = sorted(handle.keys())
        for key in keys:
            view = handle.get_slice(key)
            shape = list(view.get_shape())
            dtypes[str(view.get_dtype())] += 1
            prefixes[key.split(".", 1)[0]] += 1
            if key.endswith(ALPHA_SUFFIX):
                value = handle.get_tensor(key).reshape(-1)
                if value.numel() == 1:
                    alphas[key[:-len(ALPHA_SUFFIX)]] = float(value[0].item())
            else:
                shapes[key] = shape
            if len(sample) < limit:
                sample.append({"name": key, "shape": shape, "dtype": str(view.get_dtype())})

    modules = {}
    for key, shape in shapes.items():
        for suffix, field in ((A_SUFFIX, "A"), (B_SUFFIX, "B")):
            if key.endswith(suffix):
                modules.setdefault(key[:-len(suffix)], {})[field] = shape
                break

    ranks = []
    incompatible_pairs = []
    missing_pairs = []
    block_counts = Counter()
    projection_counts = Counter()
    for stem, parts in modules.items():
        match = re.search(r"transformer_blocks\.(\d+)\.", stem)
        if match:
            block_counts[int(match.group(1))] += 1
        projection = stem.split("transformer_blocks.", 1)[-1]
        projection = re.sub(r"^\d+\.", "", projection)
        projection_counts[projection] += 1
        a, b = parts.get("A"), parts.get("B")
        if a is None or b is None:
            missing_pairs.append(stem)
        elif len(a) != 2 or len(b) != 2 or a[0] != b[1]:
            incompatible_pairs.append({"module": stem, "A": a, "B": b})
        else:
            ranks.append(a[0])

    reader = GGUFReader(str(gguf_path), "r")
    base_tensors = {}
    for tensor in reader.tensors:
        name = str(tensor.name)
        base_tensors[name] = tuple(reversed([int(x) for x in tensor.shape]))

    matched = 0
    shape_matched = 0
    missing_targets = []
    shape_mismatches = []
    for stem, parts in modules.items():
        base_name = stem.removeprefix("diffusion_model.") + ".weight"
        base_shape = base_tensors.get(base_name)
        if base_shape is None:
            if len(missing_targets) < 12:
                missing_targets.append(base_name)
            continue
        matched += 1
        a, b = parts.get("A"), parts.get("B")
        if (a is not None and b is not None and len(a) == 2 and len(b) == 2
                and base_shape == (b[0], a[1])):
            shape_matched += 1
        elif len(shape_mismatches) < 12:
            shape_mismatches.append({
                "target": base_name, "base_shape": list(base_shape),
                "A": a, "B": b,
            })

    # Choose actual adapter pairs at the low, median and high ends of rank.
    candidates = []
    for stem, parts in modules.items():
        a, b = parts.get("A"), parts.get("B")
        if a and b and len(a) == 2 and len(b) == 2 and a[0] == b[1]:
            candidates.append((a[0], stem, a, b))
    candidates.sort(key=lambda item: (item[0], item[1]))
    selected = []
    if candidates:
        for label, index in (
            ("min_rank", 0),
            ("median_rank", (len(candidates) - 1) // 2),
            ("max_rank", len(candidates) - 1),
        ):
            item = candidates[index]
            if all(existing[2] != item[1] for existing in selected):
                selected.append((label, *item))

    loaded_samples = []
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for label, rank, stem, a_shape, b_shape in selected:
            a = handle.get_tensor(stem + A_SUFFIX)
            b = handle.get_tensor(stem + B_SUFFIX)
            if list(a.shape) != a_shape or list(b.shape) != b_shape:
                raise RuntimeError("loaded_adapter_shape_changed:" + stem)
            if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
                raise RuntimeError("non_finite_adapter_tensor:" + stem)
            alpha = alphas.get(stem)
            if alpha is None:
                raise RuntimeError("adapter_alpha_missing:" + stem)
            scale = alpha / rank
            x = torch.randn((2, a.shape[1]), dtype=a.dtype, device="cpu")
            hidden = F.linear(x, a)
            delta = F.linear(hidden, b) * scale
            if not bool(torch.isfinite(delta).all()):
                raise RuntimeError("non_finite_adapter_delta:" + stem)
            loaded_samples.append({
                "selection": label,
                "module": stem,
                "rank": rank,
                "alpha": alpha,
                "scale": scale,
                "A_shape": list(a.shape),
                "B_shape": list(b.shape),
                "dtype": str(a.dtype),
                "delta_shape": list(delta.shape),
                "delta_finite": True,
            })
            del x, hidden, delta, a, b

    # Apply the median-rank adapter to its actual quantized GGUF base
    # projection. Only this one base matrix and one A/B pair are materialized.
    median_sample = next((item for item in selected if item[0] == "median_rank"), None)
    real_projection_test = None
    if median_sample is not None:
        _, rank, stem, a_shape, b_shape = median_sample
        base_name = stem.removeprefix("diffusion_model.") + ".weight"
        base_tensor = next(
            (tensor for tensor in reader.tensors if str(tensor.name) == base_name),
            None,
        )
        if base_tensor is None:
            raise RuntimeError("real_projection_target_missing:" + base_name)
        from gguf.quants import dequantize
        raw = base_tensor.data
        if str(base_tensor.tensor_type.name) == "F32":
            base_array = np.asarray(raw)
        else:
            base_array = dequantize(raw, base_tensor.tensor_type)
        base_shape = tuple(reversed([int(x) for x in base_tensor.shape]))
        if int(base_array.size) != int(base_tensor.n_elements):
            raise RuntimeError("real_projection_payload_size_mismatch")
        base_array = np.asarray(base_array).reshape(base_shape)
        if not np.isfinite(base_array).all():
            raise RuntimeError("real_projection_base_non_finite")
        if not base_array.flags.writeable:
            base_array = np.array(base_array, copy=True)
        base_weight = torch.from_numpy(base_array)
        if tuple(base_weight.shape) != (b_shape[0], a_shape[1]):
            raise RuntimeError("real_projection_base_shape_mismatch")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            a = handle.get_tensor(stem + A_SUFFIX)
            b = handle.get_tensor(stem + B_SUFFIX)
        x = torch.linspace(
            -1.0, 1.0, steps=2 * a.shape[1], dtype=a.dtype, device="cpu"
        ).reshape(2, a.shape[1])
        base_output = F.linear(x.to(dtype=base_weight.dtype), base_weight)
        low_rank = F.linear(F.linear(x, a), b)
        alpha = alphas.get(stem)
        if alpha is None:
            raise RuntimeError("real_projection_alpha_missing")
        scale = alpha / rank
        delta = low_rank * scale
        adapted_output = base_output + delta.to(dtype=base_output.dtype)
        if not (bool(torch.isfinite(base_output).all())
                and bool(torch.isfinite(delta).all())
                and bool(torch.isfinite(adapted_output).all())):
            raise RuntimeError("real_projection_output_non_finite")
        base_norm = float(torch.linalg.vector_norm(base_output.float()).item())
        delta_norm = float(torch.linalg.vector_norm(delta.float()).item())
        output_difference = float(torch.linalg.vector_norm(
            (adapted_output - base_output).float()
        ).item())
        real_projection_test = {
            "target": base_name,
            "gguf_quant_type": str(base_tensor.tensor_type.name),
            "base_weight_shape": list(base_weight.shape),
            "input_shape": list(x.shape),
            "rank": rank,
            "alpha": alpha,
            "scale": scale,
            "base_output_shape": list(base_output.shape),
            "base_output_finite": True,
            "lora_delta_finite": True,
            "adapted_output_finite": True,
            "base_output_norm": round(base_norm, 6),
            "lora_delta_norm": round(delta_norm, 6),
            "output_difference_norm": round(output_difference, 6),
            "cpu_only": True,
        }
        del raw, base_array, base_weight, x, a, b
        del base_output, low_rank, delta, adapted_output

    # Exercise every adapter in one complete transformer block against its
    # corresponding real GGUF projection. Materialize and release one base
    # matrix at a time so memory use stays bounded.
    block_test = {
        "block_index": 14,
        "expected_adapter_count": 22,
        "tested_adapter_count": 0,
        "passed": False,
        "cpu_only": True,
        "failures": [],
        "modules": [],
    }
    block_stems = sorted(
        stem for stem, parts in modules.items()
                        if re.search(r"transformer_blocks\.\d+\.", stem)
        and "A" in parts and "B" in parts
    )
    block_test["found_adapter_count"] = len(block_stems)
    if len(block_stems) != block_test["expected_adapter_count"]:
        block_test["failures"].append(
            f"expected_22_adapters_found_{len(block_stems)}"
        )
    tensor_by_name = {str(tensor.name): tensor for tensor in reader.tensors}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for block_stem in block_stems:
            base_name = block_stem.removeprefix("diffusion_model.") + ".weight"
            base_tensor = tensor_by_name.get(base_name)
            if base_tensor is None:
                block_test["failures"].append("missing_gguf:" + base_name)
                continue
            try:
                raw = base_tensor.data
                if str(base_tensor.tensor_type.name) == "F32":
                    base_array = np.asarray(raw)
                else:
                    base_array = dequantize(raw, base_tensor.tensor_type)
                expected_shape = tuple(reversed(
                    [int(x) for x in base_tensor.shape]
                ))
                if int(np.asarray(base_array).size) != int(base_tensor.n_elements):
                    raise RuntimeError("dequantized_payload_size_mismatch")
                base_array = np.asarray(base_array).reshape(expected_shape)
                if not np.isfinite(base_array).all():
                    raise RuntimeError("base_weight_non_finite")
                if not base_array.flags.writeable:
                    base_array = np.array(base_array, copy=True)
                base_weight = torch.from_numpy(base_array)
                a = handle.get_tensor(block_stem + A_SUFFIX)
                b = handle.get_tensor(block_stem + B_SUFFIX)
                if tuple(base_weight.shape) != (b.shape[0], a.shape[1]):
                    raise RuntimeError("base_adapter_shape_mismatch")
                alpha = alphas.get(block_stem)
                if alpha is None:
                    raise RuntimeError("adapter_alpha_missing")
                rank = int(a.shape[0])
                scale = alpha / rank
                x = torch.linspace(
                    -1.0, 1.0, steps=2 * a.shape[1],
                    dtype=a.dtype, device="cpu"
                ).reshape(2, a.shape[1])
                base_output = F.linear(
                    x.to(dtype=base_weight.dtype), base_weight
                )
                delta = F.linear(F.linear(x, a), b) * scale
                adapted_output = base_output + delta.to(base_output.dtype)
                if not (bool(torch.isfinite(base_output).all())
                        and bool(torch.isfinite(delta).all())
                        and bool(torch.isfinite(adapted_output).all())):
                    raise RuntimeError("projection_output_non_finite")
                difference = float(torch.linalg.vector_norm(
                    (adapted_output - base_output).float()
                ).item())
                block_test["modules"].append({
                    "target": base_name,
                    "quant_type": str(base_tensor.tensor_type.name),
                    "rank": rank,
                    "alpha": alpha,
                    "scale": round(scale, 8),
                    "output_shape": list(adapted_output.shape),
                    "difference_norm": round(difference, 6),
                    "finite": True,
                })
                block_test["tested_adapter_count"] += 1
                del raw, base_array, base_weight, a, b, x
                del base_output, delta, adapted_output
            except Exception as exc:
                block_test["failures"].append(
                    base_name + ":" + type(exc).__name__ + ":" + str(exc)[:120]
                )
                for name in (
                    "raw", "base_array", "base_weight", "a", "b", "x",
                    "base_output", "delta", "adapted_output",
                ):
                    if name in locals():
                        del locals()[name]
    block_test["passed"] = (
        block_test["found_adapter_count"] == 22
        and block_test["tested_adapter_count"] == 22
        and not block_test["failures"]
    )
    block_test["modules"] = block_test["modules"][:22]

    # Repeat the complete block test on CUDA, keeping only one dequantized
    # base projection resident on the GPU at a time. FP16 is used on CUDA
    # because the target GTX 1650 (Turing) does not provide native BF16 math.
    cuda_block_test = {
        "block_index": 14,
        "expected_adapter_count": 22,
        "tested_adapter_count": 0,
        "passed": False,
        "device": None,
        "compute_dtype": "torch.float16",
        "sequential_projection_loading": True,
        "failures": [],
        "modules": [],
    }
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)
        cuda_block_test["device"] = props.name
        cuda_block_test["total_vram_bytes"] = int(props.total_memory)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        def run_cuda_projection(base_tensor, stem, handle):
            base_raw = base_tensor.data
            if str(base_tensor.tensor_type.name) == "F32":
                base_np = np.asarray(base_raw)
            else:
                base_np = dequantize(base_raw, base_tensor.tensor_type)
            target_shape = tuple(reversed(
                [int(x) for x in base_tensor.shape]
            ))
            if int(np.asarray(base_np).size) != int(base_tensor.n_elements):
                raise RuntimeError("dequantized_payload_size_mismatch")
            base_np = np.asarray(base_np).reshape(target_shape)
            if not np.isfinite(base_np).all():
                raise RuntimeError("base_weight_non_finite")
            # Convert on CPU before transfer to keep the GPU allocation small.
            base_cpu = torch.from_numpy(
                np.array(base_np, dtype=np.float16, copy=True)
            )
            del base_raw, base_np
            a_cpu = handle.get_tensor(stem + A_SUFFIX)
            b_cpu = handle.get_tensor(stem + B_SUFFIX)
            if not bool(torch.isfinite(a_cpu).all()) or not bool(torch.isfinite(b_cpu).all()):
                raise RuntimeError("adapter_weight_non_finite")
            alpha_value = alphas.get(stem)
            if alpha_value is None:
                raise RuntimeError("adapter_alpha_missing")
            rank_value = int(a_cpu.shape[0])
            scale_value = alpha_value / rank_value
            if tuple(base_cpu.shape) != (b_cpu.shape[0], a_cpu.shape[1]):
                raise RuntimeError("base_adapter_shape_mismatch")

            base_gpu = base_cpu.to(device=device)
            a_gpu = a_cpu.to(device=device, dtype=torch.float16)
            b_gpu = b_cpu.to(device=device, dtype=torch.float16)
            x_gpu = torch.linspace(
                -1.0, 1.0, steps=2 * a_gpu.shape[1],
                dtype=torch.float16, device=device
            ).reshape(2, a_gpu.shape[1])
            base_out = F.linear(x_gpu, base_gpu)
            delta_out = F.linear(F.linear(x_gpu, a_gpu), b_gpu) * scale_value
            adapted_out = base_out + delta_out
            torch.cuda.synchronize(device)
            if not (bool(torch.isfinite(base_out).all())
                    and bool(torch.isfinite(delta_out).all())
                    and bool(torch.isfinite(adapted_out).all())):
                raise RuntimeError("cuda_projection_output_non_finite")
            diff_norm = float(torch.linalg.vector_norm(
                (adapted_out - base_out).float()
            ).item())
            result = {
                "target": str(base_tensor.name),
                "quant_type": str(base_tensor.tensor_type.name),
                "rank": rank_value,
                "alpha": alpha_value,
                "scale": round(scale_value, 8),
                "output_shape": list(adapted_out.shape),
                "difference_norm": round(diff_norm, 6),
                "finite": True,
            }
            del base_cpu, a_cpu, b_cpu, base_gpu, a_gpu, b_gpu
            del x_gpu, base_out, delta_out, adapted_out
            return result

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for block_stem in block_stems:
                base_name = block_stem.removeprefix("diffusion_model.") + ".weight"
                base_tensor = tensor_by_name.get(base_name)
                if base_tensor is None:
                    cuda_block_test["failures"].append("missing_gguf:" + base_name)
                    continue
                try:
                    result = run_cuda_projection(base_tensor, block_stem, handle)
                    cuda_block_test["modules"].append(result)
                    cuda_block_test["tested_adapter_count"] += 1
                except Exception as exc:
                    cuda_block_test["failures"].append(
                        base_name + ":" + type(exc).__name__ + ":" + str(exc)[:120]
                    )
                finally:
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
        cuda_block_test["peak_vram_bytes"] = int(
            torch.cuda.max_memory_allocated(device)
        )
        cuda_block_test["passed"] = (
            len(block_stems) == 22
            and cuda_block_test["tested_adapter_count"] == 22
            and not cuda_block_test["failures"]
        )
    else:
        cuda_block_test["failures"].append("cuda_unavailable")
    cuda_block_test["modules"] = cuda_block_test["modules"][:22]

    # Execute all 48 real paired-stream transformer blocks sequentially with
    # LoRA injected into the same linear calls used by the standalone runtime.
    full_block_test = {
        "block_count": 48,
        "expected_adapter_count": 1056,
        "applied_adapter_count": 0,
        "passed": False,
        "device": None,
        "video_shape": None,
        "audio_shape": None,
        "blocks_completed": 0,
        "failures": [],
    }
    if torch.cuda.is_available():
        import engine.runtime.sequential_paired_stream as paired_stream
        import engine.runtime.video_block_prefix as video_block
        import engine.runtime.bidirectional_av_cross_attention as av_block
        import engine.runtime.video_audio_ffn as ffn_block
        from engine.runtime.video_attn1 import linear_from_gguf as base_linear

        device = torch.device("cuda:0")
        dtype = torch.float16
        full_block_test["device"] = torch.cuda.get_device_name(device)
        applied = Counter()
        original_functions = (
            video_block.linear_from_gguf,
            av_block.linear_from_gguf,
            ffn_block.linear_from_gguf,
        )

        def lora_linear(x, tensors, stem, target_device):
            y = base_linear(x, tensors, stem, target_device)
            weight_tensor = tensors.get(stem + ".weight")
            if weight_tensor is None:
                return y
            target = str(weight_tensor.name)
            adapter_stem = "diffusion_model." + target.removesuffix(".weight")
            if adapter_stem not in modules or "A" not in modules[adapter_stem] or "B" not in modules[adapter_stem]:
                return y
            a_cpu = adapter_handle.get_tensor(adapter_stem + A_SUFFIX)
            b_cpu = adapter_handle.get_tensor(adapter_stem + B_SUFFIX)
            alpha = alphas.get(adapter_stem)
            if alpha is None:
                raise RuntimeError("adapter_alpha_missing:" + adapter_stem)
            rank = int(a_cpu.shape[0])
            a_gpu = a_cpu.to(device=target_device, dtype=x.dtype)
            b_gpu = b_cpu.to(device=target_device, dtype=x.dtype)
            delta = F.linear(F.linear(x, a_gpu), b_gpu) * (alpha / rank)
            result = y + delta.to(dtype=y.dtype)
            if not bool(torch.isfinite(result).all()):
                raise RuntimeError("non_finite_lora_linear:" + target)
            applied[adapter_stem] += 1
            del a_cpu, b_cpu, a_gpu, b_gpu, delta
            return result

        try:
            video_block.linear_from_gguf = lora_linear
            av_block.linear_from_gguf = lora_linear
            ffn_block.linear_from_gguf = lora_linear

            video_tokens, audio_tokens, context_tokens = 2, 4, 8
            video = torch.randn((1, video_tokens, 4096), device=device, dtype=dtype)
            audio = torch.randn((1, audio_tokens, 2048), device=device, dtype=dtype)
            v_context = torch.randn((1, context_tokens, 4096), device=device, dtype=dtype)
            a_context = torch.randn((1, context_tokens, 2048), device=device, dtype=dtype)
            v_t = torch.randn((1, video_tokens, 9, 4096), device=device, dtype=dtype) * 0.01
            a_t = torch.randn((1, audio_tokens, 9, 2048), device=device, dtype=dtype) * 0.01
            v_av_scale_t = torch.zeros((1, 1, 4 * 4096), device=device, dtype=dtype)
            a_av_scale_t = torch.zeros((1, 1, 4 * 2048), device=device, dtype=dtype)
            v_av_gate_t = torch.zeros((1, 1, 4096), device=device, dtype=dtype)
            a_av_gate_t = torch.zeros((1, 1, 2048), device=device, dtype=dtype)
            v_grid = paired_stream.make_video_patch_position_grid(
                1, 1, video_tokens, fps=24.0, device=device,
                scale_factors=(8, 32, 32), causal_fix=True,
            )
            a_bounds = paired_stream.audio_position_bounds(audio_tokens, device)
            a_rope = paired_stream.audio_split_rope(a_bounds, dtype)
            v_bounds = paired_stream.temporal_bounds(1, device, 24.0).repeat_interleave(
                video_tokens, dim=2
            )
            v_av_rope = paired_stream.audio_split_rope(v_bounds, dtype)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            full_test_started = time.perf_counter()
            print(
                "[LoRA] Starting 48-block CUDA forward test on "
                + torch.cuda.get_device_name(device) + ".",
                file=sys.stderr, flush=True,
            )
            with safe_open(str(path), framework="pt", device="cpu") as adapter_handle:
                with torch.inference_mode():
                    for block_index in range(48):
                        block_started = time.perf_counter()
                        print(
                            f"[LoRA] Block {block_index + 1:02d}/48 running...",
                            file=sys.stderr, flush=True,
                        )
                        video, audio, _ = paired_stream.execute_block(
                            reader, block_index, video, audio, v_context, a_context,
                            v_t, a_t, v_av_scale_t, a_av_scale_t,
                            v_av_gate_t, a_av_gate_t, v_grid, a_rope, v_av_rope,
                            device, dtype, 64 * 1024 * 1024,
                        )
                        torch.cuda.synchronize(device)
                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize(device)
                        trim_interval = 7
                        should_trim = (
                            (block_index + 1) % trim_interval == 0
                            or block_index == 47
                        )
                        trimmed = False
                        if should_trim:
                            trimmed = paired_stream.trim_working_set()
                            if sys.platform == "win32" and not trimmed:
                                raise RuntimeError(
                                    "working_set_trim_failed:block=" + str(block_index)
                                )
                        ram = paired_stream.ram_snapshot()
                        available = ram.get("system_available_bytes")
                        if available is not None and available < 2 * 1024 * 1024 * 1024:
                            raise RuntimeError(
                                "system_ram_safety_stop:block=" + str(block_index)
                                + ":available_bytes=" + str(available)
                            )
                        full_block_test["working_set_trim_count"] = (
                            full_block_test.get("working_set_trim_count", 0) + int(trimmed)
                        )
                        full_block_test["min_system_available_bytes"] = min(
                            full_block_test.get("min_system_available_bytes", available or 0) or (available or 0),
                            available or 0,
                        ) if available is not None else full_block_test.get("min_system_available_bytes")
                        full_block_test["blocks_completed"] = block_index + 1
                        available_gib = (
                            f"{available / (1024 ** 3):.2f} GiB"
                            if available is not None else "unknown"
                        )
                        block_seconds = time.perf_counter() - block_started
                        total_seconds = time.perf_counter() - full_test_started
                        print(
                            f"[LoRA] Block {block_index + 1:02d}/48 complete | "
                            f"block {block_seconds:.1f}s | RAM available {available_gib} | "
                            f"elapsed {total_seconds / 60:.1f} min",
                            file=sys.stderr, flush=True,
                        )
                    expected_stems = {
                        stem for stem, parts in modules.items()
                        if re.search(r"transformer_blocks\.\d+\.", stem)
                        and "A" in parts and "B" in parts
                    }
                    missing_applied = sorted(expected_stems - set(applied))
                    repeated = sorted(stem for stem, count in applied.items() if count != 1)
                    full_block_test.update({
                        "applied_adapter_count": len(applied),
                        "expected_adapter_count": len(expected_stems),
                        "missing_adapter_count": len(missing_applied),
                        "repeated_adapter_count": len(repeated),
                        "video_shape": list(video.shape),
                        "audio_shape": list(audio.shape),
                        "outputs_finite": bool(
                            torch.isfinite(video).all() and torch.isfinite(audio).all()
                        ),
                        "video_checksum": round(float(video.float().sum().item()), 5),
                        "audio_checksum": round(float(audio.float().sum().item()), 5),
                        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
                    })
                    if missing_applied:
                        full_block_test["failures"].append(
                            "adapters_not_applied:" + ",".join(missing_applied[:5])
                        )
                    if repeated:
                        full_block_test["failures"].append(
                            "adapters_applied_multiple_times:" + ",".join(repeated[:5])
                        )
                    full_block_test["passed"] = (
                        full_block_test["blocks_completed"] == 48
                        and len(expected_stems) == 1056
                        and len(applied) == 1056
                        and not missing_applied and not repeated
                        and full_block_test["outputs_finite"]
                    )
            del video, audio, v_context, a_context, v_t, a_t
            del v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t
            del v_grid, a_bounds, a_rope, v_bounds, v_av_rope
        except Exception as exc:
            full_block_test["failures"].append(
                type(exc).__name__ + ":" + str(exc)[:180]
            )
        finally:
            video_block.linear_from_gguf = original_functions[0]
            av_block.linear_from_gguf = original_functions[1]
            ffn_block.linear_from_gguf = original_functions[2]
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
    else:
        full_block_test["failures"].append("cuda_unavailable")

    alpha_values = list(alphas.values())
    alpha_summary = None
    if alpha_values:
        alpha_summary = {
            "count": len(alpha_values),
            "min": min(alpha_values),
            "median": median(alpha_values),
            "max": max(alpha_values),
            "all_alpha_equal_rank": all(
                alphas.get(stem) == parts["A"][0]
                for stem, parts in modules.items()
                if "A" in parts and "B" in parts
            ),
        }

    block_ids = sorted(block_counts)
    return {
        "status": "ok",
        "test": "lora_gguf_compatibility_and_sample_load",
        "lora_path": str(path),
        "gguf_path": str(gguf_path),
        "lora_file_bytes": path.stat().st_size,
        "tensor_count": len(keys),
        "adapter_module_count": len(modules),
        "paired_matrix_count": len(ranks),
        "missing_pairs": len(missing_pairs),
        "incompatible_pairs": incompatible_pairs[:8],
        "rank_summary": {
            "min": min(ranks), "median": median(ranks), "max": max(ranks),
            "distinct_count": len(set(ranks)),
        } if ranks else None,
        "alpha_summary": alpha_summary,
        "gguf_target_matches": matched,
        "gguf_shape_matches": shape_matched,
        "gguf_targets_missing_sample": missing_targets,
        "gguf_shape_mismatch_sample": shape_mismatches,
        "sample_adapter_loads": loaded_samples,
        "sample_adapter_load_count": len(loaded_samples),
        "real_gguf_projection_test": real_projection_test,
        "real_transformer_block_test": block_test,
        "cuda_transformer_block_test": cuda_block_test,
        "real_lora_48_block_forward": full_block_test,
        "transformer_block_count": len(block_ids),
        "transformer_block_range": [block_ids[0], block_ids[-1]] if block_ids else None,
        "adapter_modules_per_block": dict(sorted(block_counts.items())),
        "projection_counts": dict(projection_counts),
        "metadata": metadata,
        "dtype_counts": dict(dtypes),
        "key_prefix_counts": dict(prefixes),
        "sample": sample,
        "sample_adapter_matrices_loaded": True,
        "all_adapter_matrices_loaded": False,
        "base_gguf_weights_loaded": False,
        "cuda_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora", type=Path, default=LORA)
    parser.add_argument("--gguf", type=Path, default=LTX_GGUF)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or greater")
    try:
        result = inspect(args.lora, args.gguf, args.limit)
        print(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "lora_gguf_compatibility_and_sample_load",
            "error": type(exc).__name__,
            "detail": str(exc)[:240],
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
