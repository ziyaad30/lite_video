#!/usr/bin/env python
"""Production-input, real-conditioned paired-block integration diagnostic.

Conditioning runs in a short-lived child process. The child exits before the
parent opens the transformer GGUF, ensuring llama_cpp/Gemma and transformer
weights/readers never overlap. Only CPU conditioning tensors cross the stage
boundary. No VAE, sampler, intermediate file, or UI is used.
"""
from __future__ import annotations

import gc
import io
import json
import multiprocessing as mp
import sys
import time
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
DEBUG = ROOT / "debugging"
for path in (ROOT, DEBUG):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from management.settings import (
    LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE,
)
from inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from test_gguf_transformer_input_projection import read_config, project
import test_gguf_adaln_timestep as adaln
from test_gguf_adaln_timestep import index_tensors, run_adaln
from ltx_video_rope import make_video_patch_position_grid, video_split_rope_frequencies
from test_gguf_audio_block_prefix import audio_position_bounds, audio_split_rope
from test_gguf_bidirectional_av_cross_attention import temporal_bounds
from test_gguf_sequential_paired_stream import (
    DEFAULT_GGUF, VIDEO_WIDTH, AUDIO_WIDTH, execute_block,
    snapshot, finite, ram_snapshot, trim_working_set,
)

FRAMES, FPS, WIDTH, HEIGHT = 73, 24.0, 512, 288
VIDEO_SIGMA, AUDIO_SIGMA = 0.35, 0.65
DEFAULT_BLOCKS = ",".join(str(i) for i in range(48))


def _conditioning_worker(send_conn, prompt, gemma_path, projection_path,
                         gguf_path, gpu_layers):
    """Isolated conditioning stage; process exit unloads llama_cpp completely."""
    try:
        from conditioning.conditioning_v23 import encode_prompt_v23

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            encoded = encode_prompt_v23(
                prompt, gemma_path, projection_path, gguf_path,
                gpu_layers=gpu_layers, gguf_reader=None,
            )
        if not isinstance(encoded, list) or len(encoded) != 1 or len(encoded[0]) != 2:
            raise RuntimeError("conditioning_result_container_invalid")
        combined, metadata = encoded[0]
        mask = metadata.get("attention_mask")
        if (combined.ndim != 3 or tuple(combined.shape) != (1, 1024, 6144)
                or combined.device.type != "cuda"
                or mask is None or tuple(mask.shape) != (1, 1024)
                or mask.dtype != torch.bool or not bool(mask.all().item())
                or not bool(torch.isfinite(combined).all().item())):
            raise RuntimeError("conditioning_context_or_mask_invalid")
        # Only compact data products cross into the transformer process stage.
        context_cpu = combined.detach().to(device="cpu", dtype=torch.float32).contiguous()
        mask_cpu = mask.detach().to(device="cpu").contiguous()
        context_array = context_cpu.numpy()
        mask_array = mask_cpu.numpy()
        del encoded, combined, metadata, mask, context_cpu, mask_cpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        send_conn.send(("ok", context_array, mask_array, {
            "context_shape": list(context_array.shape),
            "mask_shape": list(mask_array.shape),
            "context_finite": bool(np.isfinite(context_array).all()),
            "mask_all_valid": bool(mask_array.all()),
        }))
    except Exception as exc:
        try:
            send_conn.send(("error", type(exc).__name__, str(exc)[:240]))
        except Exception:
            pass
    finally:
        send_conn.close()


def run_conditioning_isolated(prompt, gemma_path, projection_path, gguf_path,
                              gpu_layers):
    ctx = mp.get_context("spawn")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_conditioning_worker,
        args=(send_conn, prompt, gemma_path, projection_path, gguf_path, gpu_layers),
        name="ltx23_conditioning_stage",
    )
    process.start()
    send_conn.close()
    try:
        message = recv_conn.recv()
    except EOFError as exc:
        process.join()
        raise RuntimeError(f"conditioning_child_no_result:exit={process.exitcode}") from exc
    finally:
        recv_conn.close()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"conditioning_child_failed:exit={process.exitcode}")
    if not message or message[0] != "ok":
        if message and message[0] == "error":
            raise RuntimeError(f"conditioning_{message[1]}:{message[2]}")
        raise RuntimeError("conditioning_child_invalid_result")
    _, context_array, mask_array, info = message
    if "llama_cpp" in sys.modules or "conditioning.conditioning_v23" in sys.modules:
        raise RuntimeError("conditioning_runtime_imported_in_transformer_process")
    return context_array, mask_array, info


def parse_blocks(value):
    blocks = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if (not blocks or len(set(blocks)) != len(blocks)
            or any(block < 0 or block >= 48 for block in blocks)):
        raise ValueError("invalid_block_list")
    return blocks


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", default=DEFAULT_BLOCKS)
    parser.add_argument("--prompt", default="A small red fox walks through a snowy forest at sunrise.")
    parser.add_argument("--gemma", default=str(GEMMA_GGUF))
    parser.add_argument("--projection", default=str(CONNECTOR_PROJECTION))
    parser.add_argument("--gguf", default=str(LTX_GGUF or DEFAULT_GGUF))
    parser.add_argument("--gpu-layers", type=int, default=15)
    parser.add_argument("--safety-free-mib", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    started = time.perf_counter()
    reader = None
    try:
        blocks = parse_blocks(args.blocks)
        torch.manual_seed(args.seed)
        gc.collect()

        # Stage 1: conditioning subprocess must terminate before transformer
        # reader/model access begins. It returns only CPU tensors.
        context_array, mask_array, conditioning_info = run_conditioning_isolated(
            args.prompt, str(args.gemma), str(args.projection),
            str(args.gguf), args.gpu_layers,
        )
        if context_array.shape != (1, 1024, 6144) or mask_array.shape != (1, 1024):
            raise RuntimeError("cpu_conditioning_boundary_shape_invalid")
        if not np.isfinite(context_array).all() or not bool(mask_array.all()):
            raise RuntimeError("cpu_conditioning_boundary_data_invalid")
        conditioning_process_exited = True

        # Initialize the transformer-stage CUDA context only after the
        # conditioning child (and its llama_cpp/CUDA runtime) has exited.
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float16
        torch.cuda.empty_cache()

        # Stage 2: only now open the transformer GGUF and prepare real inputs.
        reader = GGUFReader(str(args.gguf), "r")
        config = read_config(reader)
        if not bool(config.get("cross_attention_adaln", False)):
            raise RuntimeError("checkpoint_cross_attention_adaln_disabled")
        if not bool(config.get("use_prompt_adaln_single", True)):
            raise RuntimeError("checkpoint_prompt_adaln_disabled")
        if str(config.get("rope_type", "split")) != "split":
            raise RuntimeError("unsupported_checkpoint_rope_type")

        video_cfg = checkpoint_config(VIDEO_VAE, "video")
        audio_cfg = checkpoint_config(AUDIO_VAE, "audio")
        geometry = build_geometry(FRAMES, FPS, WIDTH, HEIGHT, video_cfg, audio_cfg)
        video_shape = tuple(geometry["video"]["latent_shape"])
        audio_shape = tuple(geometry["audio"]["latent_shape"])
        video_tokens = int(geometry["video"]["transformer_tokens"])
        audio_tokens = int(geometry["audio"]["transformer_tokens"])
        tensors = index_tensors(reader)
        adaln.DEVICE, adaln.DTYPE = device, dtype

        torch.manual_seed(args.seed)
        video_latent = torch.randn(video_shape, device=device, dtype=dtype)
        audio_latent = torch.randn(audio_shape, device=device, dtype=dtype)
        if not finite(video_latent, audio_latent):
            raise RuntimeError("initial_noise_non_finite")
        video_tokens_in = video_latent.permute(0, 2, 3, 4, 1).reshape(1, video_tokens, 128)
        audio_tokens_in = audio_latent.permute(0, 2, 1, 3).reshape(1, audio_tokens, 128)
        del video_latent, audio_latent
        video = project(video_tokens_in, tensors["patchify_proj.weight"],
                        tensors["patchify_proj.bias"], device)
        audio = project(audio_tokens_in, tensors["audio_patchify_proj.weight"],
                        tensors["audio_patchify_proj.bias"], device)
        del video_tokens_in, audio_tokens_in
        if not finite(video, audio):
            raise RuntimeError("input_projection_non_finite")

        video_grid = make_video_patch_position_grid(
            video_shape[2], video_shape[3], video_shape[4], fps=FPS,
            device=device, scale_factors=(8, 32, 32), causal_fix=True,
        )
        video_rope = video_split_rope_frequencies(
            video_grid, inner_dim=VIDEO_WIDTH, heads=32, theta=10000.0,
            max_positions=(20.0, 2048.0, 2048.0), dtype=dtype,
        )
        audio_bounds = audio_position_bounds(audio_tokens, device)
        audio_rope = audio_split_rope(audio_bounds, dtype)
        video_cross_bounds = temporal_bounds(video_shape[2], device, FPS).repeat_interleave(
            video_shape[3] * video_shape[4], dim=2
        )
        video_cross_rope = audio_split_rope(video_cross_bounds, dtype)
        if not finite(video_grid, video_rope[0], video_rope[1], audio_bounds,
                      audio_rope[0], audio_rope[1], video_cross_bounds,
                      video_cross_rope[0], video_cross_rope[1]):
            raise RuntimeError("production_rope_non_finite")

        tscale = float(config.get("timestep_scale_multiplier", 1000.0))
        avscale = float(config.get("av_ca_timestep_scale_multiplier", 1.0))
        if tscale <= 0 or avscale < 0:
            raise RuntimeError("invalid_checkpoint_timestep_scale")
        av_factor = avscale / tscale
        specs = {
            "video_main": ("adaln_single", VIDEO_WIDTH, 9, VIDEO_SIGMA * tscale),
            "audio_main": ("audio_adaln_single", AUDIO_WIDTH, 9, AUDIO_SIGMA * tscale),
            "video_prompt": ("prompt_adaln_single", VIDEO_WIDTH, 2, VIDEO_SIGMA * tscale),
            "audio_prompt": ("audio_prompt_adaln_single", AUDIO_WIDTH, 2, AUDIO_SIGMA * tscale),
            "video_av": ("av_ca_video_scale_shift_adaln_single", VIDEO_WIDTH, 4, VIDEO_SIGMA * tscale),
            "audio_av": ("av_ca_audio_scale_shift_adaln_single", AUDIO_WIDTH, 4, AUDIO_SIGMA * tscale),
            "a2v_gate": ("av_ca_a2v_gate_adaln_single", VIDEO_WIDTH, 1, AUDIO_SIGMA * tscale * av_factor),
            "v2a_gate": ("av_ca_v2a_gate_adaln_single", AUDIO_WIDTH, 1, VIDEO_SIGMA * tscale * av_factor),
        }
        outputs = {}
        for label, (prefix, width, coefficient, timestep) in specs.items():
            outputs[label] = run_adaln(tensors, prefix, width, coefficient, timestep)
        v_t = outputs["video_main"].expand(1, video_tokens, 9, VIDEO_WIDTH)
        a_t = outputs["audio_main"].expand(1, audio_tokens, 9, AUDIO_WIDTH)
        v_av_scale_t = outputs["video_av"].reshape(1, 1, 4 * VIDEO_WIDTH)
        a_av_scale_t = outputs["audio_av"].reshape(1, 1, 4 * AUDIO_WIDTH)
        v_av_gate_t = outputs["a2v_gate"].reshape(1, 1, VIDEO_WIDTH)
        a_av_gate_t = outputs["v2a_gate"].reshape(1, 1, AUDIO_WIDTH)

        # Transfer the child-produced CPU conditioning data only after the
        # child has exited and the transformer stage is active.
        context_cpu = torch.from_numpy(context_array)
        mask_cpu = torch.from_numpy(mask_array)
        v_context = context_cpu[..., :VIDEO_WIDTH].to(device=device, dtype=dtype)
        a_context = context_cpu[..., VIDEO_WIDTH:].to(device=device, dtype=dtype)
        if (not finite(v_context, a_context) or mask_cpu.dtype != torch.bool
                or not bool(mask_cpu.all().item())):
            raise RuntimeError("transformer_context_transfer_invalid")
        del context_cpu, mask_cpu, context_array, mask_array

        del tensors
        torch.cuda.synchronize(device)
        baseline = snapshot()
        baseline_allocated = baseline["allocated_bytes"]
        safety_bytes = args.safety_free_mib * 1024 * 1024
        max_peak_allocated = 0
        max_peak_reserved = 0
        max_matrix_bytes = 0
        torch.cuda.reset_peak_memory_stats(device)
        min_free_bytes = int(torch.cuda.mem_get_info()[0])
        completed = []
        for position, block in enumerate(blocks, 1):
            video, audio, matrix_bytes = execute_block(
                reader, block, video, audio, v_context, a_context,
                v_t, a_t, v_av_scale_t, a_av_scale_t,
                v_av_gate_t, a_av_gate_t,
                video_grid, audio_rope, video_cross_rope,
                device, dtype, safety_bytes,
                v_prompt_t=outputs["video_prompt"],
                a_prompt_t=outputs["audio_prompt"],
            )
            torch.cuda.synchronize(device)
            max_peak_allocated = max(max_peak_allocated, int(torch.cuda.max_memory_allocated(device)))
            max_peak_reserved = max(max_peak_reserved, int(torch.cuda.max_memory_reserved(device)))
            max_matrix_bytes = max(max_matrix_bytes, matrix_bytes)
            min_free_bytes = min(min_free_bytes, int(torch.cuda.mem_get_info()[0]))
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            after = snapshot()
            if after["allocated_bytes"] > baseline_allocated + 4 * 1024 * 1024:
                raise RuntimeError(f"block_gpu_release_failed:{block}")
            if not finite(video, audio):
                raise RuntimeError(f"block_output_non_finite:{block}")
            completed.append(block)
            if not trim_working_set() and sys.platform == "win32":
                raise RuntimeError("working_set_trim_failed")
            if position % 6 == 0 or position == len(blocks):
                print(json.dumps({
                    "event": "block_progress",
                    "completed": position,
                    "total": len(blocks),
                    "last_block": block,
                    "allocated_bytes": after["allocated_bytes"],
                    "reserved_bytes": after["reserved_bytes"],
                    "free_bytes": after["free_bytes"],
                    "peak_allocated_bytes": max_peak_allocated,
                    "peak_reserved_bytes": max_peak_reserved,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }, separators=(",", ":")), file=sys.stderr, flush=True)
            torch.cuda.reset_peak_memory_stats(device)

        output_shapes = [list(video.shape), list(audio.shape)]
        output_finite = finite(video, audio)
        checksum = float(video.float().sum().item() + audio.float().sum().item())
        del video, audio, v_context, a_context, v_t, a_t
        del v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t, outputs, specs
        del video_grid, video_rope, audio_bounds, audio_rope
        del video_cross_bounds, video_cross_rope, reader
        reader = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        cleanup = snapshot()
        result = {
            "status": "ok" if output_finite and np.isfinite(checksum) and cleanup["allocated_bytes"] <= 16 * 1024 * 1024 else "error",
            "test": "real_input_conditioned_paired_blocks",
            "conditioning": {
                **conditioning_info,
                "isolated_child_process": True,
                "child_exited_before_transformer_reader_open": conditioning_process_exited,
                "llama_cpp_absent_in_transformer_process": True,
            },
            "real_gguf_weights": True,
            "production_geometry": {
                "video_latent": list(video_shape), "video_tokens": video_tokens,
                "audio_latent": list(audio_shape), "audio_tokens": audio_tokens,
                "video_hidden": output_shapes[0], "audio_hidden": output_shapes[1],
                "fps": FPS, "width": WIDTH, "height": HEIGHT,
            },
            "real_inputs": [
                "gaussian_video_audio_latents", "video_audio_input_projections",
                "video_self_rope", "audio_self_rope", "video_cross_rope",
                "all_eight_real_adaln_paths", "real_gemma_projection_connector_context",
            ],
            "sigma_test_inputs": {"video": VIDEO_SIGMA, "audio": AUDIO_SIGMA},
            "blocks_completed": completed,
            "output_shapes": output_shapes,
            "output_finite": output_finite,
            "block_weights_released_each_boundary": True,
            "cuda": {
                "device": torch.cuda.get_device_name(device),
                "baseline_allocated": baseline_allocated,
                "peak_allocated": max_peak_allocated,
                "peak_reserved": max_peak_reserved,
                "min_free": min_free_bytes,
                "after_cleanup_allocated": cleanup["allocated_bytes"],
                "after_cleanup_reserved": cleanup["reserved_bytes"],
            },
            "ram": ram_snapshot(),
            "checksum": round(checksum, 6),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        print(json.dumps(result, separators=(",", ":")))
        return 0 if result["status"] == "ok" else 1
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "real_input_conditioned_paired_blocks",
            "error_type": type(exc).__name__,
            "error": str(exc)[:220],
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }, separators=(",", ":")))
        return 1
    finally:
        if reader is not None:
            del reader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
