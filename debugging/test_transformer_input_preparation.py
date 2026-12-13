#!/usr/bin/env python
"""Real T2V latent, projection, RoPE, and timestep/AdaLN input preparation test.

Uses real GGUF input-projection/AdaLN weights and checkpoint-derived VAE
geometry. Does not load a VAE, Gemma, or transformer block and writes no files.
The sigma values are explicit smoke-test inputs, not a sampler schedule.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEBUG = ROOT / "debugging"
if str(DEBUG) not in sys.path:
    sys.path.insert(0, str(DEBUG))

from management.settings import LTX_GGUF, VIDEO_VAE, AUDIO_VAE
from inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from test_gguf_transformer_input_projection import read_config, project
import test_gguf_adaln_timestep as adaln
from test_gguf_adaln_timestep import index_tensors, run_adaln, add_table, tensor_cpu
from ltx_video_rope import make_video_patch_position_grid, video_split_rope_frequencies
from test_gguf_audio_block_prefix import audio_position_bounds, audio_split_rope
from test_gguf_bidirectional_av_cross_attention import temporal_bounds

FRAMES, FPS, WIDTH, HEIGHT = 73, 24.0, 512, 288
VIDEO_WIDTH, AUDIO_WIDTH = 4096, 2048
VIDEO_SIGMA, AUDIO_SIGMA = 0.35, 0.65
BLOCK = 0


def ram_snapshot():
    try:
        import psutil
        return {
            "process_rss": int(psutil.Process().memory_info().rss),
            "system_available": int(psutil.virtual_memory().available),
        }
    except Exception:
        return {"process_rss": None, "system_available": None}


def require_finite(label, *values):
    for value in values:
        if not bool(torch.isfinite(value).all().item()):
            raise RuntimeError("non_finite:" + label)


@torch.inference_mode()
def main() -> int:
    started = time.perf_counter()
    reader = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float16
        adaln.DEVICE = device
        adaln.DTYPE = dtype

        video_cfg = checkpoint_config(VIDEO_VAE, "video")
        audio_cfg = checkpoint_config(AUDIO_VAE, "audio")
        geometry = build_geometry(FRAMES, FPS, WIDTH, HEIGHT, video_cfg, audio_cfg)
        video_shape = tuple(geometry["video"]["latent_shape"])
        audio_shape = tuple(geometry["audio"]["latent_shape"])
        video_tokens = int(geometry["video"]["transformer_tokens"])
        audio_tokens = int(geometry["audio"]["transformer_tokens"])

        torch.manual_seed(1234)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        reader = GGUFReader(str(LTX_GGUF), "r")
        config = read_config(reader)
        if not bool(config.get("cross_attention_adaln", False)):
            raise RuntimeError("checkpoint_cross_attention_adaln_disabled")
        if not bool(config.get("use_prompt_adaln_single", True)):
            raise RuntimeError("checkpoint_prompt_adaln_disabled")
        if str(config.get("rope_type", "split")) != "split":
            raise RuntimeError("unsupported_checkpoint_rope_type")
        tensors = index_tensors(reader)

        # Initial fully-denoised T2V state: unit Gaussian noise in the
        # transformer latent dtype, matching each modality's exact geometry.
        video_latent = torch.randn(video_shape, device=device, dtype=dtype)
        audio_latent = torch.randn(audio_shape, device=device, dtype=dtype)
        require_finite("initial_noise", video_latent, audio_latent)
        video_noise_std = float(video_latent.float().std().item())
        audio_noise_std = float(audio_latent.float().std().item())
        video_tokens_in = video_latent.permute(0, 2, 3, 4, 1).reshape(1, video_tokens, 128)
        audio_tokens_in = audio_latent.permute(0, 2, 1, 3).reshape(1, audio_tokens, 128)
        del video_latent, audio_latent

        video_hidden = project(
            video_tokens_in, tensors["patchify_proj.weight"],
            tensors["patchify_proj.bias"], device
        )
        audio_hidden = project(
            audio_tokens_in, tensors["audio_patchify_proj.weight"],
            tensors["audio_patchify_proj.bias"], device
        )
        del video_tokens_in, audio_tokens_in
        require_finite("input_projection", video_hidden, audio_hidden)

        # Production self-attention and cross-modal temporal RoPE coordinates.
        video_grid = make_video_patch_position_grid(
            video_shape[2], video_shape[3], video_shape[4],
            fps=FPS, device=device, scale_factors=(8, 32, 32),
            causal_fix=True,
        )
        video_self_rope = video_split_rope_frequencies(
            video_grid, inner_dim=VIDEO_WIDTH, heads=32,
            theta=10000.0, max_positions=(20.0, 2048.0, 2048.0),
            dtype=dtype,
        )
        audio_bounds = audio_position_bounds(audio_tokens, device)
        audio_rope = audio_split_rope(audio_bounds, dtype)
        video_cross_bounds = temporal_bounds(video_shape[2], device, FPS).repeat_interleave(
            video_shape[3] * video_shape[4], dim=2
        )
        video_cross_rope = audio_split_rope(video_cross_bounds, dtype)
        require_finite(
            "rope", video_grid, video_self_rope[0], video_self_rope[1],
            audio_bounds, audio_rope[0], audio_rope[1],
            video_cross_bounds, video_cross_rope[0], video_cross_rope[1],
        )

        # Distinct sigma values deliberately exercise modality routing.
        # A full T2V denoise mask is 1, so timestep = mask * sigma.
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
        # A2V gate uses audio sigma; V2A gate uses video sigma.
        outputs = {}
        for label, (prefix, width, coefficient, timestep) in specs.items():
            outputs[label] = run_adaln(tensors, prefix, width, coefficient, timestep)
            require_finite(label, outputs[label])

        # Validate broadcast-to-token semantics for the primary 9-row streams.
        video_modulation = outputs["video_main"].expand(1, video_tokens, 9, VIDEO_WIDTH)
        audio_modulation = outputs["audio_main"].expand(1, audio_tokens, 9, AUDIO_WIDTH)

        # Combine the real global prompt/AV AdaLN outputs with block-0 learned
        # tables exactly once, checking the shapes consumed by paired blocks.
        prefix = f"transformer_blocks.{BLOCK}."
        def table(name):
            return tensors[prefix + name]

        v_main = add_table(outputs["video_main"], table("scale_shift_table"), 9, VIDEO_WIDTH)
        a_main = add_table(outputs["audio_main"], table("audio_scale_shift_table"), 9, AUDIO_WIDTH)
        v_prompt = add_table(outputs["video_prompt"], table("prompt_scale_shift_table"), 2, VIDEO_WIDTH)
        a_prompt = add_table(outputs["audio_prompt"], table("audio_prompt_scale_shift_table"), 2, AUDIO_WIDTH)

        v_av_table = tensor_cpu(table("scale_shift_table_a2v_ca_video")).to(device=device, dtype=dtype)
        a_av_table = tensor_cpu(table("scale_shift_table_a2v_ca_audio")).to(device=device, dtype=dtype)
        v_av = outputs["video_av"] + v_av_table[None, None, :4]
        a_av = outputs["audio_av"] + a_av_table[None, None, :4]
        a2v_gate = outputs["a2v_gate"] + v_av_table[None, None, 4:5]
        v2a_gate = outputs["v2a_gate"] + a_av_table[None, None, 4:5]
        require_finite(
            "combined_modulation", video_modulation, audio_modulation,
            v_main, a_main, v_prompt, a_prompt, v_av, a_av, a2v_gate, v2a_gate,
        )

        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        prepared_shapes = {
            "video_latent": list(geometry["video"]["latent_shape"]),
            "video_tokens": int(video_hidden.shape[1]),
            "video_hidden": list(video_hidden.shape),
            "audio_latent": list(geometry["audio"]["latent_shape"]),
            "audio_tokens": int(audio_hidden.shape[1]),
            "audio_hidden": list(audio_hidden.shape),
        }
        position_shapes = {
            "video_self_grid": list(video_grid.shape),
            "video_self_rope": list(video_self_rope[0].shape),
            "audio_bounds": list(audio_bounds.shape),
            "audio_rope": list(audio_rope[0].shape),
            "video_cross_bounds": list(video_cross_bounds.shape),
            "video_cross_rope": list(video_cross_rope[0].shape),
        }
        modulation_shapes = {
            "video_main": list(video_modulation.shape),
            "audio_main": list(audio_modulation.shape),
            "prompts": [list(v_prompt.shape), list(a_prompt.shape)],
            "av_scale_shift": [list(v_av.shape), list(a_av.shape)],
            "opposite_sigma_gates": [list(a2v_gate.shape), list(v2a_gate.shape)],
        }
        del table
        del video_hidden, audio_hidden, video_grid, video_self_rope
        del audio_bounds, audio_rope, video_cross_bounds, video_cross_rope
        del video_modulation, audio_modulation, v_main, a_main, v_prompt, a_prompt
        del v_av_table, a_av_table, v_av, a_av, a2v_gate, v2a_gate
        del outputs, specs, tensors, reader
        reader = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        allocated_after_cleanup = int(torch.cuda.memory_allocated(device))
        reserved_after_cleanup = int(torch.cuda.memory_reserved(device))
        result = {
            "status": "ok",
            "test": "real_t2v_transformer_input_preparation",
            "geometry": prepared_shapes,
            "initial_noise": {
                "dtype": str(dtype),
                "video_gaussian": True,
                "audio_gaussian": True,
                "video_std": round(video_noise_std, 5),
                "audio_std": round(audio_noise_std, 5),
                "finite": True,
            },
            "positions": {
                **position_shapes,
                "fps": FPS,
                "finite": True,
            },
            "timestep": {
                "video_sigma_test_input": VIDEO_SIGMA,
                "audio_sigma_test_input": AUDIO_SIGMA,
                "timestep_scale_multiplier": tscale,
                "av_ca_timestep_scale_multiplier": avscale,
                "full_denoise_mask": 1.0,
                **modulation_shapes,
                "all_eight_real_adaln_paths_finite": True,
                "block_tables_combined": True,
            },
            "real_gguf_weights": True,
            "cuda": {
                "device": torch.cuda.get_device_name(device),
                "peak_allocated": peak_allocated,
                "peak_reserved": peak_reserved,
                "allocated_after_cleanup": allocated_after_cleanup,
                "reserved_after_cleanup": reserved_after_cleanup,
            },
            "ram": ram_snapshot(),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        print(json.dumps(result, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "real_t2v_transformer_input_preparation",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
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
