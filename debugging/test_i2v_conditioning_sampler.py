#!/usr/bin/env python
"""Standalone LTX-2.3 I2V conditioning + real-GGUF sampler diagnostic.

This deliberately lives under debugging/. It does not import or modify app.py
and does not write intermediate images or latents.

The reference image is encoded with the same Scalerack -> center-crop -> VAE
path already verified by test_i2v_resize_crop_encode.py. The first causal
video latent is then frozen with a zero denoise mask, zero per-token timestep,
and clean-latent post-processing, following the official LTX conditioning path.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from safetensors import safe_open
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import (
    LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE,
)
from debugging.test_i2v_resize_crop_encode import preprocess_reference_image
from VAE.standalone_video_vae.runtime import StandaloneVideoVAE
from engine.generate import (
    DEFAULT_BLOCKS, run_conditioning_isolated, parse_blocks, make_sigma_schedule,
    output_timestep_embedding, output_head,
)
from engine.runtime.inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from engine.runtime.transformer_input_projection import read_config, project
import engine.runtime.adaln_timestep as adaln
from engine.runtime.adaln_timestep import index_tensors, run_adaln
from engine.runtime.ltx_video_rope import make_video_patch_position_grid
from engine.runtime.audio_block_prefix import audio_position_bounds, audio_split_rope
from engine.runtime.bidirectional_av_cross_attention import temporal_bounds
from engine.runtime.sequential_paired_stream import (
    VIDEO_WIDTH, AUDIO_WIDTH, execute_block, snapshot, finite, ram_snapshot,
    trim_working_set,
)



def install_lora_runtime(lora_path: Path, strength: float):
    """Patch the exact linear entry points used by the proven paired-stream sampler."""
    from engine.runtime import video_block_prefix as video_block
    from engine.runtime import audio_block_prefix as audio_block
    from engine.runtime import bidirectional_av_cross_attention as av_block
    from engine.runtime import video_audio_ffn as ffn_block
    from engine.runtime.video_attn1 import linear_from_gguf as base_linear

    handle = safe_open(str(lora_path), framework="pt", device="cpu")
    handle.__enter__()
    alpha = {}
    keys = set(handle.keys())
    adapter_stems = {key[:-len(".lora_A.weight")] for key in keys
                     if key.endswith(".lora_A.weight")}
    for key in keys:
        if key.endswith(".alpha"):
            try:
                alpha[key[:-6]] = float(handle.get_tensor(key).float().item())
            except Exception:
                pass
    applied = {}

    def lora_linear(x, tensors, stem, device):
        output = base_linear(x, tensors, stem, device)
        weight = tensors.get(stem + ".weight")
        if weight is None:
            return output
        target = str(weight.name)
        if not target.startswith("transformer_blocks."):
            return output
        adapter_stem = "diffusion_model." + target.removesuffix(".weight")
        if adapter_stem not in adapter_stems:
            return output
        a_cpu = handle.get_tensor(adapter_stem + ".lora_A.weight")
        b_cpu = handle.get_tensor(adapter_stem + ".lora_B.weight")
        rank = int(a_cpu.shape[0])
        scale = alpha.get(adapter_stem, float(rank)) / rank
        if tuple(b_cpu.shape) != (output.shape[-1], a_cpu.shape[0]):
            raise RuntimeError("lora_runtime_shape_mismatch:" + adapter_stem)
        a = a_cpu.to(device=x.device, dtype=x.dtype)
        b = b_cpu.to(device=x.device, dtype=x.dtype)
        delta = F.linear(F.linear(x, a), b) * (scale * strength)
        result = output + delta.to(output.dtype)
        applied[adapter_stem] = applied.get(adapter_stem, 0) + 1
        del a_cpu, b_cpu, a, b, delta
        return result

    modules = (video_block, audio_block, av_block, ffn_block)
    originals = [(module, module.linear_from_gguf) for module in modules]
    for module in modules:
        module.linear_from_gguf = lora_linear
    return {"handle": handle, "originals": originals, "loaded": loaded,
            "applied": applied, "adapter_stems": adapter_stems,
            "strength": float(strength)}


def restore_lora_runtime(state):
    if state is None:
        return
    for module, original in state["originals"]:
        module.linear_from_gguf = original
    state["handle"].__exit__(None, None, None)


def encode_reference(path: Path, width: int, height: int, vae_path: Path):
    original_size, resized_size, crop_size, pixels = preprocess_reference_image(
        path, width, height
    )
    vae = None
    try:
        vae = StandaloneVideoVAE(str(vae_path))
        latent = vae.encode(pixels)
        if (latent.ndim != 5 or tuple(latent.shape) !=
                (1, 128, 1, height // 32, width // 32)):
            raise RuntimeError("reference_latent_shape_invalid:" + str(list(latent.shape)))
        if not bool(torch.isfinite(latent).all().item()):
            raise RuntimeError("reference_latent_non_finite")
        encoder_cpu = all(p.device.type == "cpu" for p in vae.model.encoder.parameters())
        if not encoder_cpu:
            raise RuntimeError("video_vae_encoder_not_offloaded")
        result = {
            "original_rgb": list(original_size),
            "resized_cover": list(resized_size),
            "center_crop": list(crop_size),
            "latent_shape": list(latent.shape),
            "encoder_cpu_after_encode": encoder_cpu,
        }
        return latent.detach().to(device="cpu", dtype=torch.float32).contiguous(), result
    finally:
        if vae is not None:
            vae.close()
        del pixels
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def decode_i2v_latents_and_mux(video_latent, audio_latent, args):
    """Decode both modalities sequentially, then mux and verify one MP4."""
    import engine.generate as generation
    from VAE.standalone_audio_vae.runtime import StandaloneAudioVAE

    video_vae = audio_vae = None
    frames = waveform = None
    try:
        video_vae = StandaloneVideoVAE(str(args.vae), allow_tiled_fallback=True)
        frames = video_vae.decode(video_latent)
        torch.cuda.synchronize()
        expected_video = [1, args.frames, args.height, args.width, 3]
        if list(frames.shape) != expected_video:
            raise RuntimeError("video_vae_output_shape_invalid:" + str(list(frames.shape)))
        video_vae.close()
        video_vae = None
        del video_latent
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        audio_vae = StandaloneAudioVAE(str(args.audio_vae), device="cuda")
        waveform = audio_vae.decode(audio_latent)
        torch.cuda.synchronize()
        audio_shape = list(waveform.shape)
        sample_rate = audio_vae.output_sample_rate
        if len(audio_shape) != 3 or audio_shape[0] != 1 or audio_shape[1] != 2:
            raise RuntimeError("audio_vae_output_shape_invalid:" + str(audio_shape))
        audio_vae.close()
        audio_vae = None
        del audio_latent
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        # Reuse the already-tested mux implementation, supplying this run's FPS.
        previous_fps = generation.FPS
        try:
            generation.FPS = float(args.fps)
            mux_info = generation._write_joined_media(
                frames, waveform, sample_rate, args.output
            )
        finally:
            generation.FPS = previous_fps
        return {
            "video_vae": {"status": "ok", "shape": expected_video},
            "audio_vae": {"status": "ok", "shape": audio_shape,
                          "sample_rate": int(sample_rate)},
            "mux": mux_info,
        }
    finally:
        if video_vae is not None:
            video_vae.close()
        if audio_vae is not None:
            audio_vae.close()
        del frames, waveform
        gc.collect()
        torch.cuda.empty_cache()


def per_token_adaln(tensors, prefix: str, width: int, coefficient: int,
                    active_timestep: float, conditioned_tokens: int,
                    total_tokens: int, device, dtype):
    """Official mask semantics: conditioned tokens use timestep 0; others use sigma."""
    clean = run_adaln(tensors, prefix, width, coefficient, 0.0)
    active = run_adaln(tensors, prefix, width, coefficient, active_timestep)
    result = torch.cat((
        clean.expand(1, conditioned_tokens, coefficient, width),
        active.expand(1, total_tokens - conditioned_tokens, coefficient, width),
    ), dim=1)
    del clean, active
    return result.to(device=device, dtype=dtype)


def per_token_output_embedding(tensors, active_timestep: float, conditioned_tokens: int,
                               total_tokens: int, device, dtype):
    clean = output_timestep_embedding(
        tensors, "adaln_single", VIDEO_WIDTH, 0.0
    )
    active = output_timestep_embedding(
        tensors, "adaln_single", VIDEO_WIDTH, active_timestep
    )
    result = torch.cat((
        clean.expand(1, conditioned_tokens, VIDEO_WIDTH),
        active.expand(1, total_tokens - conditioned_tokens, VIDEO_WIDTH),
    ), dim=1)
    del clean, active
    return result.to(device=device, dtype=dtype)


def run(args):
    started = time.perf_counter()
    reader = None
    vae_result = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        if args.steps <= 0:
            raise ValueError("steps_must_be_positive")
        if not np.isfinite(args.lora_strength):
            raise ValueError("lora_strength_must_be_finite")
        if args.frames < 9 or args.frames > 481 or (args.frames - 9) % 8:
            raise ValueError("frames_must_be_9_plus_8k_between_9_and_481")
        if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
            raise ValueError("width_height_must_be_multiples_of_32")
        if args.fps <= 0:
            raise ValueError("fps_must_be_positive")
        for path in (args.image, args.vae, args.audio_vae, args.gguf,
                     args.gemma, args.projection):
            if not path.is_file():
                raise FileNotFoundError(str(path))

        blocks = parse_blocks(args.blocks)
        sigmas = make_sigma_schedule(args.steps)

        # Stage 1: encode and unload the Video VAE before Gemma or transformer work.
        print(json.dumps({"event": "stage", "stage": "image_encode"}), file=sys.stderr, flush=True)
        image_latent_cpu, vae_result = encode_reference(
            args.image, args.width, args.height, args.vae
        )
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

        # Stage 2: use the same isolated real Gemma + connector conditioning path as T2V.
        print(json.dumps({"event": "stage", "stage": "text_conditioning"}), file=sys.stderr, flush=True)
        context_array, mask_array, conditioning_info = run_conditioning_isolated(
            args.prompt, str(args.gemma), str(args.projection),
            str(args.gguf), args.gpu_layers,
        )
        if (context_array.shape != (1, 1024, 6144)
                or mask_array.shape != (1, 1024)
                or not np.isfinite(context_array).all()
                or not bool(mask_array.all())):
            raise RuntimeError("text_conditioning_boundary_invalid")

        # Stage 3: actual GGUF transformer and sampler, with no app.py involvement.
        print(json.dumps({"event": "stage", "stage": "i2v_sampling"}), file=sys.stderr, flush=True)
        lora_state = None
        if args.lora is not None:
            if not args.lora.is_file():
                raise FileNotFoundError(str(args.lora))
            lora_state = install_lora_runtime(args.lora, args.lora_strength)
            print(json.dumps({"event": "lora_enabled", "path": str(args.lora),
                              "strength": args.lora_strength,
                              "adapter_targets": len(lora_state["adapter_stems"])}),
                  file=sys.stderr, flush=True)
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float16
        torch.manual_seed(args.seed)
        torch.cuda.empty_cache()

        reader = GGUFReader(str(args.gguf), "r")
        config = read_config(reader)
        if not bool(config.get("cross_attention_adaln", False)):
            raise RuntimeError("checkpoint_cross_attention_adaln_disabled")
        if not bool(config.get("use_prompt_adaln_single", True)):
            raise RuntimeError("checkpoint_prompt_adaln_disabled")
        if str(config.get("rope_type", "split")) != "split":
            raise RuntimeError("unsupported_checkpoint_rope_type")

        video_cfg = checkpoint_config(args.vae, "video")
        audio_cfg = checkpoint_config(args.audio_vae, "audio")
        geometry = build_geometry(
            args.frames, args.fps, args.width, args.height, video_cfg, audio_cfg
        )
        video_shape = tuple(geometry["video"]["latent_shape"])
        audio_shape = tuple(geometry["audio"]["latent_shape"])
        video_tokens = int(geometry["video"]["transformer_tokens"])
        audio_tokens = int(geometry["audio"]["transformer_tokens"])
        latent_h, latent_w = video_shape[-2:]
        conditioned_tokens = latent_h * latent_w
        if tuple(image_latent_cpu.shape) != (1, 128, 1, latent_h, latent_w):
            raise RuntimeError("image_latent_does_not_match_video_geometry")
        tensors = index_tensors(reader)
        adaln.DEVICE, adaln.DTYPE = device, dtype

        image_latent = image_latent_cpu.to(device=device, dtype=dtype)
        del image_latent_cpu
        clean_video = torch.zeros(video_shape, device=device, dtype=dtype)
        clean_video[:, :, :1] = image_latent
        video_denoise_mask = torch.ones(
            (1, 1, video_shape[2], 1, 1), device=device, dtype=dtype
        )
        video_denoise_mask[:, :, :1] = 0.0

        # Official GaussianNoiser semantics: noise target tokens, retain clean
        # conditioning tokens exactly. The first latent is the image latent.
        video_sample = torch.randn(video_shape, device=device, dtype=dtype)
        video_sample[:, :, :1] = image_latent
        audio_sample = torch.randn(audio_shape, device=device, dtype=dtype)
        if not finite(video_sample, audio_sample, image_latent):
            raise RuntimeError("initial_i2v_latents_non_finite")

        input_tensors = {
            name: tensors[name] for name in (
                "patchify_proj.weight", "patchify_proj.bias",
                "audio_patchify_proj.weight", "audio_patchify_proj.bias",
            )
        }

        video_grid = make_video_patch_position_grid(
            video_shape[2], latent_h, latent_w, fps=args.fps,
            device=device, scale_factors=(8, 32, 32), causal_fix=True,
        )
        audio_bounds = audio_position_bounds(audio_tokens, device)
        audio_rope = audio_split_rope(audio_bounds, dtype)
        video_cross_bounds = temporal_bounds(video_shape[2], device, args.fps).repeat_interleave(
            latent_h * latent_w, dim=2
        )
        video_cross_rope = audio_split_rope(video_cross_bounds, dtype)

        context_cpu = torch.from_numpy(context_array)
        v_context = context_cpu[..., :VIDEO_WIDTH].to(device=device, dtype=dtype)
        a_context = context_cpu[..., VIDEO_WIDTH:].to(device=device, dtype=dtype)
        del context_cpu, context_array, mask_array
        if not finite(v_context, a_context):
            raise RuntimeError("text_context_non_finite")

        tscale = float(config.get("timestep_scale_multiplier", 1000.0))
        avscale = float(config.get("av_ca_timestep_scale_multiplier", 1.0))
        if tscale <= 0 or avscale < 0:
            raise RuntimeError("invalid_checkpoint_timestep_scale")
        av_factor = avscale / tscale
        norm_eps = float(config.get("norm_eps", 1e-6))

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        max_peak_allocated = 0
        max_peak_reserved = 0
        min_free_bytes = int(torch.cuda.mem_get_info()[0])
        completed_pairs = 0
        total_pairs = len(blocks) * args.steps
        step_summaries = []

        for step_index, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:]), 1):
            video_tokens_in = video_sample.permute(0, 2, 3, 4, 1).reshape(1, video_tokens, 128)
            audio_tokens_in = audio_sample.permute(0, 2, 1, 3).reshape(1, audio_tokens, 128)
            video = project(video_tokens_in, input_tensors["patchify_proj.weight"],
                            input_tensors["patchify_proj.bias"], device)
            audio = project(audio_tokens_in, input_tensors["audio_patchify_proj.weight"],
                            input_tensors["audio_patchify_proj.bias"], device)
            del video_tokens_in, audio_tokens_in

            # Per-token video main + AV scale/shift timesteps. The official
            # prompt AdaLN and cross-modal gates remain on modality-level sigma.
            v_t = per_token_adaln(
                tensors, "adaln_single", VIDEO_WIDTH, 9, sigma * tscale,
                conditioned_tokens, video_tokens, device, dtype,
            )
            v_av_scale_t = per_token_adaln(
                tensors, "av_ca_video_scale_shift_adaln_single", VIDEO_WIDTH, 4,
                sigma * tscale, conditioned_tokens, video_tokens, device, dtype,
            ).reshape(1, video_tokens, 4 * VIDEO_WIDTH)
            a_t = run_adaln(tensors, "audio_adaln_single", AUDIO_WIDTH, 9, sigma * tscale)
            a_t = a_t.expand(1, audio_tokens, 9, AUDIO_WIDTH)
            outputs = {
                "video_prompt": run_adaln(tensors, "prompt_adaln_single", VIDEO_WIDTH, 2, sigma * tscale),
                "audio_prompt": run_adaln(tensors, "audio_prompt_adaln_single", AUDIO_WIDTH, 2, sigma * tscale),
                "audio_av": run_adaln(tensors, "av_ca_audio_scale_shift_adaln_single", AUDIO_WIDTH, 4, sigma * tscale),
                "a2v_gate": run_adaln(tensors, "av_ca_a2v_gate_adaln_single", VIDEO_WIDTH, 1, sigma * tscale * av_factor),
                "v2a_gate": run_adaln(tensors, "av_ca_v2a_gate_adaln_single", AUDIO_WIDTH, 1, sigma * tscale * av_factor),
            }
            a_av_scale_t = outputs["audio_av"].reshape(1, 1, 4 * AUDIO_WIDTH)
            v_av_gate_t = outputs["a2v_gate"].reshape(1, 1, VIDEO_WIDTH)
            a_av_gate_t = outputs["v2a_gate"].reshape(1, 1, AUDIO_WIDTH)

            video_output_embedding = per_token_output_embedding(
                tensors, sigma * tscale, conditioned_tokens, video_tokens, device, dtype
            )
            audio_output_embedding = output_timestep_embedding(
                tensors, "audio_adaln_single", AUDIO_WIDTH, sigma * tscale
            )
            safety_bytes = args.safety_free_mib * 1024 * 1024
            baseline_allocated = snapshot()["allocated_bytes"]

            for position, block in enumerate(blocks, 1):
                video, audio, _ = execute_block(
                    reader, block, video, audio, v_context, a_context,
                    v_t, a_t, v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t,
                    video_grid, audio_rope, video_cross_rope, device, dtype, safety_bytes,
                    v_prompt_t=outputs["video_prompt"], a_prompt_t=outputs["audio_prompt"],
                )
                torch.cuda.synchronize(device)
                max_peak_allocated = max(max_peak_allocated, int(torch.cuda.max_memory_allocated(device)))
                max_peak_reserved = max(max_peak_reserved, int(torch.cuda.max_memory_reserved(device)))
                min_free_bytes = min(min_free_bytes, int(torch.cuda.mem_get_info()[0]))
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device)
                after = snapshot()
                if after["allocated_bytes"] > baseline_allocated + 4 * 1024 * 1024:
                    raise RuntimeError(f"block_gpu_release_failed:step={step_index},block={block}")
                if not finite(video, audio):
                    raise RuntimeError(f"block_output_non_finite:step={step_index},block={block}")
                completed_pairs += 1
                if not trim_working_set() and sys.platform == "win32":
                    raise RuntimeError("working_set_trim_failed")
                progress_ram = ram_snapshot()
                print(json.dumps({
                    "event": "block_progress", "step": step_index, "steps": args.steps,
                    "completed_pairs": completed_pairs, "total_pairs": total_pairs,
                    "block": block, "allocated_bytes": after["allocated_bytes"],
                    "free_bytes": after["free_bytes"],
                    "elapsed_seconds": round(time.perf_counter() - started, 2),
                    "process_rss_bytes": progress_ram.get("process_rss_bytes"),
                    "system_available_bytes": progress_ram.get("system_available_bytes"),
                    "lora_targets_applied": len(lora_state["applied"]) if lora_state else 0,
                }, separators=(",", ":")), file=sys.stderr, flush=True)
                torch.cuda.reset_peak_memory_stats(device)

            video_velocity_tokens = output_head(
                video, video_output_embedding, tensors, "video", VIDEO_WIDTH, norm_eps
            )
            audio_velocity_tokens = output_head(
                audio, audio_output_embedding, tensors, "audio", AUDIO_WIDTH, norm_eps
            )
            video_velocity = video_velocity_tokens.reshape(
                1, video_shape[2], latent_h, latent_w, 128
            ).permute(0, 4, 1, 2, 3).contiguous()
            # Audio tokens flatten the latent channel and frequency axes
            # together: [B, audio_t, 8 * audio_freq]. Undo that exact
            # packing to recover [B, 8, audio_t, audio_freq].
            audio_velocity = audio_velocity_tokens.reshape(
                1, audio_shape[2], audio_shape[1], audio_shape[3]
            ).permute(0, 2, 1, 3).contiguous()

            # X0Model uses per-token sigma = denoise_mask * modality sigma.
            # The official post-process then blends clean conditioning latents.
            video_sigma = video_denoise_mask * sigma
            video_x0 = video_sample - video_velocity * video_sigma
            video_x0 = (
                video_x0 * video_denoise_mask
                + clean_video * (1.0 - video_denoise_mask)
            ).to(video_sample.dtype)
            audio_x0 = audio_sample - sigma * audio_velocity

            video_next = video_sample + (
                (video_sample - video_x0) / sigma
            ) * (sigma_next - sigma)
            audio_next = audio_sample + (
                (audio_sample - audio_x0) / sigma
            ) * (sigma_next - sigma)

            if not finite(video_next, audio_next, video_x0, audio_x0):
                raise RuntimeError(f"i2v_sampler_non_finite:step={step_index}")
            pinned = video_next[:, :, :1]
            if not torch.equal(pinned, image_latent):
                max_error = float((pinned.float() - image_latent.float()).abs().max().item())
                raise RuntimeError(f"conditioned_first_latent_drifted:{max_error}")
            target_video_changed = not torch.equal(
                video_next[:, :, 1:], video_sample[:, :, 1:]
            )
            audio_changed = not torch.equal(audio_next, audio_sample)
            if not target_video_changed or not audio_changed:
                raise RuntimeError(
                    f"sampler_latents_not_updated:step={step_index}:"
                    f"video={target_video_changed}:audio={audio_changed}"
                )
            step_summaries.append({
                "step": step_index, "sigma": sigma, "sigma_next": sigma_next,
                "finite": True, "first_latent_exact": True,
                "target_video_changed": target_video_changed,
                "audio_changed": audio_changed,
            })
            del video, audio, video_velocity_tokens, audio_velocity_tokens
            del video_velocity, audio_velocity, video_x0, audio_x0
            del video_output_embedding, audio_output_embedding
            del v_t, a_t, v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t
            del outputs
            video_sample, audio_sample = video_next, audio_next
            del video_next, audio_next
            torch.cuda.synchronize(device)

        lora_summary = None
        if lora_state is not None:
            expected = lora_state["adapter_stems"]
            used = set(lora_state["applied"])
            lora_summary = {
                "enabled": True, "strength": lora_state["strength"],
                "adapter_targets": len(expected), "targets_applied": len(used),
                "missing_targets": len(expected - used),
                "repeat_call_mismatches": sum(
                    1 for count in lora_state["applied"].values() if count != args.steps
                ),
                "passed": len(expected) == 1056 and used == expected
                          and all(count == args.steps for count in lora_state["applied"].values()),
            }
            restore_lora_runtime(lora_state)
            lora_state = None
        output_shapes = [list(video_sample.shape), list(audio_sample.shape)]
        video_latent_cpu = video_sample.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        audio_latent_cpu = audio_sample.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        del video_sample, audio_sample, image_latent, clean_video, video_denoise_mask
        del v_context, a_context, tensors, input_tensors
        del video_grid, audio_bounds, audio_rope, video_cross_bounds, video_cross_rope
        del reader
        reader = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        print(json.dumps({"event": "stage", "stage": "video_audio_decode"}), file=sys.stderr, flush=True)
        media_result = decode_i2v_latents_and_mux(
            video_latent_cpu, audio_latent_cpu, args
        )
        del video_latent_cpu, audio_latent_cpu
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        result = {
            "status": "ok" if lora_summary is None or lora_summary["passed"] else "error",
            "test": "i2v_conditioning_video_audio_lora" if lora_summary is not None else "i2v_conditioning_video_audio",
            "media": media_result,
            "output_latent_shapes": output_shapes,
            "official_conditioning": {
                "binding": "VideoConditionByLatentIndex",
                "latent_index": 0,
                "strength": 1.0,
                "conditioned_tokens": conditioned_tokens,
                "total_video_tokens": video_tokens,
                "denoise_mask_first_latent": 0.0,
                "denoise_mask_target": 1.0,
                "per_token_timestep_first_latent": 0.0,
                "per_token_timestep_target": "sigma",
                "clean_latent_post_process": True,
            },
            "image_encode": vae_result,
            "lora": lora_summary,
            "text_conditioning": {
                **conditioning_info,
                "isolated_child_process": True,
                "real_gemma_connector_context": True,
            },
            "real_gguf_weights": True,
            "blocks": list(blocks),
            "block_step_pairs_completed": completed_pairs,
            "block_step_pairs_total": total_pairs,
            "latent_shapes": {
                "video": output_shapes[0],
                "audio": output_shapes[1],
            },
            "sampler": {
                "step_count": args.steps,
                "sigma_schedule": list(sigmas),
                "first_latent_exact_after_every_step": True,
                "steps": step_summaries,
            },
            "cuda": {
                "device": torch.cuda.get_device_name(device),
                "peak_allocated_mb": round(max_peak_allocated / 1024**2, 1),
                "peak_reserved_mb": round(max_peak_reserved / 1024**2, 1),
                "minimum_free_mb": round(min_free_bytes / 1024**2, 1),
                "allocated_mb_at_result": round(snapshot()["allocated_bytes"] / 1024**2, 1),
            },
            "ram": ram_snapshot(),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        print(json.dumps(result, separators=(",", ":")))
        return 0 if result["status"] == "ok" else 1

    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({
            "status": "error",
            "test": "i2v_conditioning_sampler",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }, separators=(",", ":")))
        return 1
    finally:
        if reader is not None:
            del reader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Reference image")
    parser.add_argument("--prompt", default="The woman smiles, looks at the camera and says 'wow, this is truly amazing... and it works'")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--frames", type=int, default=73)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--lora", type=Path, default=None,
                        help="Optional LoRA safetensors; omitted means LoRA is disabled.")
    parser.add_argument("--lora-strength", type=float, default=1.0)
    parser.add_argument("--blocks", default=DEFAULT_BLOCKS)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--gpu-layers", type=int, default=15)
    parser.add_argument("--safety-free-mib", type=int, default=512)
    parser.add_argument("--gguf", type=Path, default=LTX_GGUF)
    parser.add_argument("--gemma", type=Path, default=GEMMA_GGUF)
    parser.add_argument("--projection", type=Path, default=CONNECTOR_PROJECTION)
    parser.add_argument("--vae", type=Path, default=VIDEO_VAE)
    parser.add_argument("--audio-vae", type=Path, default=AUDIO_VAE)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs" / "debugging" / "i2v_conditioning_sampler.mp4",
    )
    args = parser.parse_args()
    if args.gguf is None:
        parser.error("LTX GGUF path is not configured.")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
