"""Execute all 48 sequential real paired AV transformer blocks for no-start T2V.

Uses real GGUF patchify/AdaLN/block weights and production RoPE builders.
Conditioning contexts are synthetic shape-valid tensors, not Gemma output.
No ComfyUI, VAE weight loading, sampler, or file output.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import LTX_GGUF, VIDEO_VAE, AUDIO_VAE
from pipelines.runtime.inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from pipelines.runtime.t2v_latent_init import initialize_t2v_noise
from pipelines.runtime.transformer_input_projection import read_config, project
from pipelines.runtime import adaln_timestep as adaln
from pipelines.runtime.generation import make_sigma_schedule, output_timestep_embedding
from pipelines.runtime.ltx_video_rope import make_video_patch_position_grid, video_split_rope_frequencies
from pipelines.runtime.audio_block_prefix import audio_position_bounds, audio_split_rope
from pipelines.runtime.video_attn1 import GGUFNameIndex
from pipelines.runtime.sequential_paired_stream import execute_block, trim_working_set
from pipelines.runtime.bidirectional_av_cross_attention import temporal_bounds
from pipelines.t2v_pipeline import _masked_video_adaln, _masked_video_output_embedding

FRAMES, FPS, WIDTH, HEIGHT, STEPS, SEED = 97, 24.0, 544, 256, 8, 20261216
VIDEO_WIDTH, AUDIO_WIDTH = 4096, 2048


@torch.inference_mode()
def main():
    reader = None
    print("[test] initializing CUDA and loading model metadata", flush=True)
    previous_device, previous_dtype = adaln.DEVICE, adaln.DTYPE
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        if not LTX_GGUF.is_file():
            raise FileNotFoundError(str(LTX_GGUF))
        video_cfg = checkpoint_config(VIDEO_VAE, "video")
        audio_cfg = checkpoint_config(AUDIO_VAE, "audio")
        geometry = build_geometry(FRAMES, FPS, WIDTH, HEIGHT, video_cfg, audio_cfg)
        video_shape = tuple(geometry["video"]["latent_shape"])
        audio_shape = tuple(geometry["audio"]["latent_shape"])
        video_tokens = int(geometry["video"]["transformer_tokens"])
        audio_tokens = int(audio_shape[2])
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float16
        adaln.DEVICE, adaln.DTYPE = device, dtype
        torch.manual_seed(SEED)

        print("[test] loading GGUF and preparing T2V inputs", flush=True)
        reader = GGUFReader(str(LTX_GGUF), "r")
        config = read_config(reader)
        if not bool(config.get("cross_attention_adaln", False)):
            raise RuntimeError("checkpoint_cross_attention_adaln_disabled")
        if not bool(config.get("use_prompt_adaln_single", True)):
            raise RuntimeError("checkpoint_prompt_adaln_disabled")
        if str(config.get("rope_type", "split")) != "split":
            raise RuntimeError("unsupported_checkpoint_rope_type")
        tensors = adaln.index_tensors(reader)

        video_latent, audio_latent, video_mask = initialize_t2v_noise(
            video_shape, audio_shape, SEED, device, dtype
        )
        video_tokens_in = video_latent.permute(0, 2, 3, 4, 1).reshape(1, video_tokens, 128)
        audio_tokens_in = audio_latent.permute(0, 2, 1, 3).reshape(1, audio_tokens, 128)
        video = project(video_tokens_in, tensors["patchify_proj.weight"],
                        tensors["patchify_proj.bias"], device)
        audio = project(audio_tokens_in, tensors["audio_patchify_proj.weight"],
                        tensors["audio_patchify_proj.bias"], device)
        del video_latent, audio_latent, video_tokens_in, audio_tokens_in

        # Shape-valid positive conditioning contexts at the production split boundary.
        v_context = torch.randn((1, 1024, VIDEO_WIDTH), device=device, dtype=dtype)
        a_context = torch.randn((1, 1024, AUDIO_WIDTH), device=device, dtype=dtype)

        tscale = float(config.get("timestep_scale_multiplier", 1000.0))
        avscale = float(config.get("av_ca_timestep_scale_multiplier", 1.0))
        if tscale <= 0 or avscale < 0:
            raise RuntimeError("invalid_checkpoint_timestep_scale")
        av_factor = avscale / tscale
        video_sigma, audio_sigma = make_sigma_schedule(STEPS)[0], make_sigma_schedule(STEPS)[0]
        token_mask = video_mask.permute(0, 2, 3, 4, 1).reshape(1, video_tokens)

        v_t = _masked_video_adaln(
            tensors, "adaln_single", VIDEO_WIDTH, 9, video_sigma,
            token_mask, tscale, device, dtype,
        )
        v_av_scale_t = _masked_video_adaln(
            tensors, "av_ca_video_scale_shift_adaln_single", VIDEO_WIDTH, 4,
            video_sigma, token_mask, tscale, device, dtype,
        ).reshape(1, video_tokens, 4 * VIDEO_WIDTH)
        specs = {
            "audio_main": ("audio_adaln_single", AUDIO_WIDTH, 9, audio_sigma * tscale),
            "video_prompt": ("prompt_adaln_single", VIDEO_WIDTH, 2, video_sigma * tscale),
            "audio_prompt": ("audio_prompt_adaln_single", AUDIO_WIDTH, 2, audio_sigma * tscale),
            "audio_av": ("av_ca_audio_scale_shift_adaln_single", AUDIO_WIDTH, 4, audio_sigma * tscale),
            "a2v_gate": ("av_ca_a2v_gate_adaln_single", VIDEO_WIDTH, 1, video_sigma * tscale * av_factor),
            "v2a_gate": ("av_ca_v2a_gate_adaln_single", AUDIO_WIDTH, 1, audio_sigma * tscale * av_factor),
        }
        outputs = {
            name: adaln.run_adaln(tensors, prefix, width, coeff, timestep)
            for name, (prefix, width, coeff, timestep) in specs.items()
        }
        a_t = outputs["audio_main"].expand(1, audio_tokens, 9, AUDIO_WIDTH)
        a_av_scale_t = outputs["audio_av"].reshape(1, 1, 4 * AUDIO_WIDTH)
        v_av_gate_t = outputs["a2v_gate"].reshape(1, 1, VIDEO_WIDTH)
        a_av_gate_t = outputs["v2a_gate"].reshape(1, 1, AUDIO_WIDTH)
        video_prompt_t = outputs["video_prompt"]
        audio_prompt_t = outputs["audio_prompt"]
        video_output_embedding = _masked_video_output_embedding(
            tensors, video_sigma, token_mask, tscale, device, dtype
        )
        audio_output_embedding = output_timestep_embedding(
            tensors, "audio_adaln_single", AUDIO_WIDTH, audio_sigma * tscale
        )

        v_grid = make_video_patch_position_grid(
            video_shape[2], video_shape[3], video_shape[4], fps=FPS,
            device=device, scale_factors=(8, 32, 32), causal_fix=True,
        )
        v_rope = video_split_rope_frequencies(
            v_grid, inner_dim=VIDEO_WIDTH, heads=32, theta=10000.0,
            max_positions=(20.0, 2048.0, 2048.0), dtype=dtype,
        )
        a_bounds = audio_position_bounds(audio_tokens, device)
        a_rope = audio_split_rope(a_bounds, dtype)
        v_cross_bounds = temporal_bounds(video_shape[2], device, FPS).repeat_interleave(
            video_shape[3] * video_shape[4], dim=2
        )
        v_cross_rope = audio_split_rope(v_cross_bounds, dtype)

        # Verify the exact block-0 learned tables consumed by execute_block().
        block_prefix = "transformer_blocks.0."
        table_shapes = {
            "scale_shift_table": (9, VIDEO_WIDTH),
            "audio_scale_shift_table": (9, AUDIO_WIDTH),
            "prompt_scale_shift_table": (2, VIDEO_WIDTH),
            "audio_prompt_scale_shift_table": (2, AUDIO_WIDTH),
            "scale_shift_table_a2v_ca_video": (5, VIDEO_WIDTH),
            "scale_shift_table_a2v_ca_audio": (5, AUDIO_WIDTH),
        }
        for name, expected in table_shapes.items():
            full_name = block_prefix + name
            if full_name not in tensors:
                raise RuntimeError("missing_block_table:" + full_name)
            table = adaln.stage_f16(tensors[full_name])
            if tuple(table.shape) != expected or not bool(torch.isfinite(table).all()):
                raise RuntimeError("block_table_invalid:" + name)
            del table

        boundary = [
            video, audio, v_context, a_context, v_t, a_t, v_av_scale_t,
            a_av_scale_t, v_av_gate_t, a_av_gate_t, video_prompt_t,
            audio_prompt_t, video_output_embedding, audio_output_embedding,
            v_grid, v_rope[0], v_rope[1], a_rope[0], a_rope[1],
            v_cross_rope[0], v_cross_rope[1],
        ]
        if not all(bool(torch.isfinite(value).all()) for value in boundary):
            raise RuntimeError("first_block_input_non_finite")
        expected_shapes = {
            "video": [1, video_tokens, VIDEO_WIDTH],
            "audio": [1, audio_tokens, AUDIO_WIDTH],
            "video_context": [1, 1024, VIDEO_WIDTH],
            "audio_context": [1, 1024, AUDIO_WIDTH],
            "video_adaln": [1, video_tokens, 9, VIDEO_WIDTH],
            "audio_adaln": [1, audio_tokens, 9, AUDIO_WIDTH],
            "video_av_adaln": [1, video_tokens, 4 * VIDEO_WIDTH],
            "audio_av_adaln": [1, 1, 4 * AUDIO_WIDTH],
            "video_prompt_adaln": [1, 1, 2, VIDEO_WIDTH],
            "audio_prompt_adaln": [1, 1, 2, AUDIO_WIDTH],
        }
        actual_shapes = {
            "video": list(video.shape), "audio": list(audio.shape),
            "video_context": list(v_context.shape), "audio_context": list(a_context.shape),
            "video_adaln": list(v_t.shape), "audio_adaln": list(a_t.shape),
            "video_av_adaln": list(v_av_scale_t.shape),
            "audio_av_adaln": list(a_av_scale_t.shape),
            "video_prompt_adaln": list(video_prompt_t.shape),
            "audio_prompt_adaln": list(audio_prompt_t.shape),
        }
        for name, expected in expected_shapes.items():
            if actual_shapes[name] != expected:
                raise RuntimeError("first_block_shape_mismatch:" + name)
        print("[test] prepared inputs; executing all 48 paired blocks", flush=True)
        # Execute blocks sequentially, feeding each AV output forward.
        block_index = GGUFNameIndex(reader)
        torch.cuda.reset_peak_memory_stats(device)
        block_matrix_bytes = {}
        trim_events = []
        for block in range(48):
            print(f"[block {block + 1}/48] executing paired AV transformer block {block}", flush=True)
            video, audio, matrix_bytes = execute_block(
                reader, block, video, audio, v_context, a_context,
                v_t, a_t, v_av_scale_t, a_av_scale_t,
                v_av_gate_t, a_av_gate_t, v_grid, a_rope, v_cross_rope,
                device, dtype, 1_000_000_000,
                v_prompt_t=video_prompt_t, a_prompt_t=audio_prompt_t,
                tensor_index=block_index,
            )
            torch.cuda.synchronize(device)
            if tuple(video.shape) != (1, video_tokens, VIDEO_WIDTH):
                raise RuntimeError(f"block{block}_video_output_shape_mismatch")
            if tuple(audio.shape) != (1, audio_tokens, AUDIO_WIDTH):
                raise RuntimeError(f"block{block}_audio_output_shape_mismatch")
            if not bool(torch.isfinite(video).all()) or not bool(torch.isfinite(audio).all()):
                raise RuntimeError(f"block{block}_output_non_finite")
            block_matrix_bytes[str(block)] = matrix_bytes
            # Preserve the production Windows working-set trim cadence.
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            if (block + 1) % 7 == 0:
                trimmed = trim_working_set()
                if sys.platform == "win32" and not trimmed:
                    raise RuntimeError(f"working_set_trim_not_invoked_after_block_{block + 1}")
                trim_events.append({"after_block": block, "invoked": bool(trimmed)})
                print(f"[memory] working-set trim after block {block}; invoked={bool(trimmed)}", flush=True)
            print(f"[block {block + 1}/16] complete; outputs finite", flush=True)
        print("[test] all 48 blocks complete; emitting result", flush=True)
        print(json.dumps({
            "status": "ok", "test": "no_start_t2v_48_sequential_real_paired_blocks",
            "frames": FRAMES, "fps": FPS, "resolution": [WIDTH, HEIGHT],
            "video_tokens": video_tokens, "audio_tokens": audio_tokens,
            "blocks_executed": list(range(48)), "block0_tables_checked": len(table_shapes),
            "real_gguf_patchify_and_adaln": True,
            "real_block_tables": True, "production_rope": True,
            "conditioning_context": "synthetic_shape_valid",
            "all_inputs_finite": True, "input_shapes": actual_shapes,
            "real_gguf_block_weights": True, "sequential_forward_invoked": True,
            "video_output_shape": list(video.shape),
            "audio_output_shape": list(audio.shape),
            "outputs_finite": True, "max_staged_matrix_bytes_by_block": block_matrix_bytes,
            "transformer_blocks_executed": 48, "sampler_invoked": False,
            "working_set_trim_interval": 7, "working_set_trim_events": trim_events,
            "cuda_used": True, "comfyui_imports": False, "files_written": False,
            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)),
        }, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error", "test": "no_start_t2v_sixteen_sequential_real_paired_blocks",
            "error_type": type(exc).__name__, "error": str(exc)[:220],
        }, separators=(",", ":")))
        return 1
    finally:
        adaln.DEVICE, adaln.DTYPE = previous_device, previous_dtype
        if reader is not None:
            del reader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
