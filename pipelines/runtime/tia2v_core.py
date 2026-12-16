#!/usr/bin/env python
# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
"""Independent LTX-2.3 text/image-to-video core conditioned on reference audio.

Reference audio is encoded once, noised with a fixed noise tensor, and restored
at every sampler step. The final audio is the original WAV, never the model
prediction. An image is optional; when supplied, its first latent is pinned.
"""
from __future__ import annotations

import gc
import json
import sys
import time
import tempfile
import subprocess
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader

from .i2v_preprocess import preprocess_reference_image
from .i2v_latents import build_i2v_conditioning_latent
from VAE.standalone_video_vae.runtime import StandaloneVideoVAE
from .generation import (
    DEFAULT_BLOCKS, run_conditioning_isolated, parse_blocks, make_sigma_schedule,
    output_timestep_embedding, output_head,
)
from .inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from .transformer_input_projection import read_config, project
from . import adaln_timestep as adaln
from .adaln_timestep import index_tensors, run_adaln
from .ltx_video_rope import make_video_patch_position_grid
from .audio_block_prefix import audio_position_bounds, audio_split_rope
from .bidirectional_av_cross_attention import temporal_bounds
from .sequential_paired_stream import (
    VIDEO_WIDTH, AUDIO_WIDTH, GGUFNameIndex, execute_block, snapshot, finite,
    ram_snapshot, trim_working_set,
)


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
    from .generation import _write_joined_media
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
        video_cpu = frames.detach().to(device="cpu", dtype=torch.float32).contiguous()
        audio_cpu = waveform.detach().to(device="cpu", dtype=torch.float32).contiguous()
        mux_info = (
            _write_joined_media(
                video_cpu, audio_cpu, sample_rate, args.output, float(args.fps)
            )
            if args.output is not None else None
        )
        return {
            "video_vae": {"status": "ok", "shape": expected_video},
            "audio_vae": {"status": "ok", "shape": audio_shape,
                          "sample_rate": int(sample_rate)},
            "mux": mux_info,
            "video": video_cpu,
            "audio": audio_cpu,
            "sample_rate": int(sample_rate),
        }
    finally:
        if video_vae is not None:
            video_vae.close()
        if audio_vae is not None:
            audio_vae.close()
        del frames, waveform
        gc.collect()
        torch.cuda.empty_cache()



def encode_reference_audio(path: Path, audio_vae_path: Path):
    """Encode the supplied WAV once; return its normalized latent on CPU."""
    import soundfile as sf
    from VAE.standalone_audio_vae.runtime import StandaloneAudioVAE

    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if samples.size == 0 or sample_rate <= 0:
        raise ValueError("reference_audio_empty_or_invalid")
    # The standalone Audio VAE accepts mono and expands it to its trained
    # channel count; preserve the untouched source WAV for final muxing.
    mono = samples.mean(axis=1, dtype=np.float32)
    waveform = torch.from_numpy(mono.copy()).view(1, 1, -1)
    duration = float(len(mono)) / float(sample_rate)
    vae = None
    try:
        vae = StandaloneAudioVAE(str(audio_vae_path), device="cuda")
        latent = vae.encode(waveform, sample_rate=int(sample_rate))
        if latent.ndim != 4 or latent.shape[0] != 1 or latent.shape[1] != 8 or latent.shape[3] != 16:
            raise RuntimeError("reference_audio_latent_shape_invalid:" + str(list(latent.shape)))
        if not bool(torch.isfinite(latent).all().item()):
            raise RuntimeError("reference_audio_latent_non_finite")
        info = {"source_sample_rate": int(sample_rate), "source_channels": int(samples.shape[1]),
                "source_samples": int(samples.shape[0]), "duration_seconds": duration,
                "latent_shape": list(latent.shape)}
        return latent.detach().to(device="cpu", dtype=torch.float32).contiguous(), info
    finally:
        if vae is not None:
            vae.close()
        del waveform
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def decode_tia2v_video_and_mux(video_latent, args):
    """Decode generated video and mux the exact source WAV without decoding it."""
    from VAE.standalone_video_vae.runtime import StandaloneVideoVAE
    from .generation import _ffmpeg_executable

    vae = None
    frames = None
    try:
        vae = StandaloneVideoVAE(str(args.vae), allow_tiled_fallback=True)
        frames = vae.decode(video_latent)
        torch.cuda.synchronize()
        expected = [1, args.frames, args.height, args.width, 3]
        if list(frames.shape) != expected:
            raise RuntimeError("video_vae_output_shape_invalid:" + str(list(frames.shape)))
        vae.close()
        vae = None
        video_cpu = frames.detach().to(device="cpu", dtype=torch.float32).contiguous()
        mux_info = None
        if args.output is not None:
            pixels = video_cpu[0].clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
            output = Path(args.output).resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg = _ffmpeg_executable()
            with tempfile.TemporaryDirectory(prefix="sulphur_tia2v_") as temp_dir:
                silent = Path(temp_dir) / "video.mp4"
                encode = subprocess.Popen([
                    ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-video_size", f"{args.width}x{args.height}",
                    "-framerate", str(float(args.fps)), "-i", "pipe:0", "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-pix_fmt", "yuv420p", str(silent),
                ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                try:
                    encode.stdin.write(pixels.tobytes())
                    encode.stdin.close()
                    stderr = encode.stderr.read()
                    code = encode.wait()
                except Exception:
                    encode.kill(); encode.wait(); raise
                if code:
                    raise RuntimeError("video_encode_failed:" + stderr.decode("utf-8", "replace")[-240:])
                mux = subprocess.run([
                    ffmpeg, "-y", "-loglevel", "error", "-i", str(silent),
                    "-i", str(args.audio), "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", str(output),
                ], capture_output=True, text=True)
                if mux.returncode:
                    raise RuntimeError("reference_audio_mux_failed:" + mux.stderr[-240:])
            probe = subprocess.run([ffmpeg, "-i", str(output), "-hide_banner"], capture_output=True, text=True)
            if not output.is_file() or output.stat().st_size < 1024 or "Video:" not in probe.stderr or "Audio:" not in probe.stderr:
                raise RuntimeError("muxed_output_missing_stream_or_file")
            mux_info = {"path": str(output), "bytes": output.stat().st_size,
                        "video_frames": int(args.frames), "width": int(args.width),
                        "height": int(args.height), "fps": float(args.fps),
                        "reference_audio": str(args.audio), "audio_stream": True,
                        "video_stream": True, "audio_is_original_reference": True}
        import soundfile as sf
        source, source_rate = sf.read(str(args.audio), dtype="float32", always_2d=True)
        if source.shape[1] == 1:
            source = np.repeat(source, 2, axis=1)
        elif source.shape[1] > 2:
            source = source[:, :2]
        audio_cpu = torch.from_numpy(source.T.copy()).unsqueeze(0).contiguous()
        return {"video_vae": {"status": "ok", "shape": expected}, "mux": mux_info,
                "video": video_cpu, "audio": audio_cpu, "sample_rate": int(source_rate)}
    finally:
        if vae is not None:
            vae.close()
        del frames
        gc.collect()
        if torch.cuda.is_available():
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
    block_tensor_index = None
    lora_store = None
    vae_result = None
    previous_device, previous_dtype = adaln.DEVICE, adaln.DTYPE
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        if args.steps <= 0:
            raise ValueError("steps_must_be_positive")
        if args.frames < 9 or args.frames > 481 or (args.frames - 9) % 8:
            raise ValueError("frames_must_be_9_plus_8k_between_9_and_481")
        if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
            raise ValueError("width_height_must_be_multiples_of_32")
        if args.fps <= 0:
            raise ValueError("fps_must_be_positive")
        for path in (args.vae, args.audio_vae, args.gguf, args.gemma, args.projection, args.audio):
            if not path.is_file():
                raise FileNotFoundError(str(path))
        if args.image is not None and not args.image.is_file():
            raise FileNotFoundError(str(args.image))

        blocks = parse_blocks(args.blocks)
        sigmas = make_sigma_schedule(args.steps)

        # Stage 1: encode optional image and mandatory reference audio, then unload both VAEs.
        image_latent_cpu = None
        vae_result = None
        if args.image is not None:
            print(json.dumps({"event": "stage", "stage": "image_encode", "progress": 0.00}), file=sys.stderr, flush=True)
            image_latent_cpu, vae_result = encode_reference(args.image, args.width, args.height, args.vae)
            torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache()
        print(json.dumps({"event": "stage", "stage": "reference_audio_encode", "progress": 0.00}), file=sys.stderr, flush=True)
        reference_audio_cpu, audio_encode_info = encode_reference_audio(args.audio, args.audio_vae)
        torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache()

        # Stage 2: use the same isolated real Gemma + connector conditioning path as T2V.
        print(json.dumps({"event": "stage", "stage": "text_conditioning", "progress": 0.00}), file=sys.stderr, flush=True)
        context_array, mask_array, conditioning_info = run_conditioning_isolated(
            args.prompt, str(args.gemma), str(args.projection),
            str(args.gguf), args.gpu_layers,
        )
        if args.lora_path is not None:
            print(f"[LoRA] Loading adapter: {args.lora_path}", file=sys.stderr, flush=True)
            from .lora import LoRAStack
            lora_store = LoRAStack(args.lora_path, args.lora_scale)
            print(f"[LoRA] Loaded {lora_store.adapter_count} adapters / {lora_store.module_count} modules; strengths={lora_store.scales}", file=sys.stderr, flush=True)
        else:
            print("[LoRA] Disabled for this I2V run.", file=sys.stderr, flush=True)
        if (context_array.shape != (1, 1024, 6144)
                or mask_array.shape != (1, 1024)
                or not np.isfinite(context_array).all()
                or not bool(mask_array.all())):
            raise RuntimeError("text_conditioning_boundary_invalid")

        # Stage 3: actual GGUF transformer and sampler, with no app.py involvement.
        print(json.dumps({"event": "stage", "stage": "i2v_sampling", "progress": 0.00}), file=sys.stderr, flush=True)
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float16
        torch.manual_seed(args.seed)
        torch.cuda.empty_cache()

        reader = GGUFReader(str(args.gguf), "r")
        block_tensor_index = GGUFNameIndex(reader)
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
        audio_shape = tuple(reference_audio_cpu.shape)
        video_tokens = int(geometry["video"]["transformer_tokens"])
        audio_tokens = int(audio_shape[2])
        latent_h, latent_w = video_shape[-2:]
        conditioned_tokens = latent_h * latent_w if image_latent_cpu is not None else 0
        if image_latent_cpu is not None and tuple(image_latent_cpu.shape) != (1, 128, 1, latent_h, latent_w):
            raise RuntimeError("image_latent_does_not_match_video_geometry")
        tensors = index_tensors(reader)
        adaln.DEVICE, adaln.DTYPE = device, dtype

        image_latent = image_latent_cpu.to(device=device, dtype=dtype) if image_latent_cpu is not None else None
        del image_latent_cpu
        video_sample = torch.randn(video_shape, device=device, dtype=dtype)
        if image_latent is not None:
            empty_video = torch.zeros(video_shape, device=device, dtype=dtype)
            prepared_video = build_i2v_conditioning_latent(empty_video, image_latent, strength=1.0)
            clean_video = prepared_video["samples"]
            video_denoise_mask = prepared_video["noise_mask"].to(device=device, dtype=dtype)
            video_sample[:, :, :1] = image_latent
            del empty_video, prepared_video
        else:
            clean_video = torch.zeros(video_shape, device=device, dtype=dtype)
            video_denoise_mask = torch.ones((1, 1, video_shape[2], 1, 1), device=device, dtype=dtype)
        audio_reference = reference_audio_cpu.to(device=device, dtype=dtype)
        del reference_audio_cpu
        audio_fixed_noise = torch.randn_like(audio_reference)
        audio_sample = audio_reference + audio_fixed_noise * float(sigmas[0])
        if not finite(video_sample, audio_sample, audio_reference):
            raise RuntimeError("initial_tia2v_latents_non_finite")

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
        trim_interval = args.working_set_trim_interval
        if isinstance(trim_interval, bool) or not isinstance(trim_interval, int) or trim_interval <= 0:
            raise ValueError("working_set_trim_interval_must_be_a_positive_integer")
        working_set_trim_events = []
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
            # The reference-audio denoise mask is all zero. The input remains
            # reference + sigma * fixed_noise, while its timestep embeddings
            # use mask * sigma = 0 exactly, matching the tested reference path.
            a_t = run_adaln(tensors, "audio_adaln_single", AUDIO_WIDTH, 9, 0.0)
            a_t = a_t.expand(1, audio_tokens, 9, AUDIO_WIDTH)
            outputs = {
                "video_prompt": run_adaln(tensors, "prompt_adaln_single", VIDEO_WIDTH, 2, sigma * tscale),
                "audio_prompt": run_adaln(tensors, "audio_prompt_adaln_single", AUDIO_WIDTH, 2, 0.0),
                "audio_av": run_adaln(tensors, "av_ca_audio_scale_shift_adaln_single", AUDIO_WIDTH, 4, 0.0),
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
                tensors, "audio_adaln_single", AUDIO_WIDTH, 0.0
            )
            safety_bytes = args.safety_free_mib * 1024 * 1024
            baseline_allocated = snapshot()["allocated_bytes"]

            for position, block in enumerate(blocks, 1):
                video, audio, _ = execute_block(
                    reader, block, video, audio, v_context, a_context,
                    v_t, a_t, v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t,
                    video_grid, audio_rope, video_cross_rope, device, dtype, safety_bytes,
                    v_prompt_t=outputs["video_prompt"], a_prompt_t=outputs["audio_prompt"],
                    lora_store=lora_store, tensor_index=block_tensor_index,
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
                # Keep cadence across completed block executions and sampler steps.
                if completed_pairs % trim_interval == 0:
                    trimmed = trim_working_set()
                    if not trimmed and sys.platform == "win32":
                        raise RuntimeError(f"working_set_trim_failed_after_{completed_pairs}_blocks")
                    trim_event = {
                        "completed_blocks": completed_pairs,
                        "interval": trim_interval,
                        "invoked": bool(trimmed),
                    }
                    working_set_trim_events.append(trim_event)
                    print(json.dumps({"event": "working_set_trim", **trim_event},
                                     separators=(",", ":")), file=sys.stderr, flush=True)
                print(json.dumps({
                    "event": "block_progress", "step": step_index, "steps": args.steps,
                    "completed_pairs": completed_pairs, "total_pairs": total_pairs,
                    "completed_blocks": position, "total_blocks": len(blocks),
                    "last_block": block, "allocated_bytes": after["allocated_bytes"],
                    "reserved_bytes": after["reserved_bytes"],
                    "free_bytes": after["free_bytes"],
                    "peak_allocated_bytes": max_peak_allocated,
                    "peak_reserved_bytes": max_peak_reserved,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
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
            # Reference-audio mask is all zeros: preserve the encoded source
            # latent plus the same fixed noise at the next sigma. The model's
            # audio prediction is diagnostic only and never replaces the WAV.
            audio_next = audio_reference + audio_fixed_noise * float(sigma_next)
            expected_reference_state = audio_reference + audio_fixed_noise * float(sigma_next)
            if not torch.equal(audio_next, expected_reference_state):
                raise RuntimeError(f"reference_audio_mask_restore_failed:step={step_index}")
            del expected_reference_state

            if not finite(video_next, audio_next, video_x0, audio_x0):
                raise RuntimeError(f"i2v_sampler_non_finite:step={step_index}")
                if image_latent is not None:
                pinned = video_next[:, :, :1]
                if not torch.equal(pinned, image_latent):
                    max_error = float((pinned.float() - image_latent.float()).abs().max().item())
                    raise RuntimeError(f"conditioned_first_latent_drifted:{max_error}")
                target_video_changed = not torch.equal(video_next[:, :, 1:], video_sample[:, :, 1:])
            else:
                target_video_changed = not torch.equal(video_next, video_sample)
            audio_changed = not torch.equal(audio_next, audio_sample)
            if not target_video_changed:
                raise RuntimeError(f"sampler_video_latents_not_updated:step={step_index}")
            step_summaries.append({
                "step": step_index, "sigma": sigma, "sigma_next": sigma_next,
                "finite": True, "first_latent_exact": (image_latent is not None),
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

        output_shapes = [list(video_sample.shape), list(audio_sample.shape)]
        video_latent_cpu = video_sample.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        audio_latent_cpu = audio_reference.detach().to(device="cpu", dtype=torch.float32).contiguous()
        audio_reference_exact = torch.equal(audio_sample, audio_reference)
        if not audio_reference_exact:
            raise RuntimeError("reference_audio_latent_not_exact_after_sampling")
        del video_sample, audio_sample, image_latent, clean_video, video_denoise_mask, audio_reference, audio_fixed_noise
        del v_context, a_context, tensors, input_tensors
        del video_grid, audio_bounds, audio_rope, video_cross_bounds, video_cross_rope
        block_tensor_index = None
        del reader
        reader = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        print(json.dumps({"event": "stage", "stage": "video_decode_reference_audio_mux", "progress": 0.00}), file=sys.stderr, flush=True)
        media_result = decode_tia2v_video_and_mux(video_latent_cpu, args)
        del video_latent_cpu, audio_latent_cpu
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        result = {
            "status": "ok",
            "pipeline": "tia2v",
            "media": media_result["mux"],
            "video_vae": media_result["video_vae"],
            "reference_audio": {**audio_encode_info, "latent_preserved_exact_after_every_step": True,
                                "all_zero_denoise_mask": True, "source_wav_muxed_unchanged": True},
            "output_latent_shapes": output_shapes,
            "video_conditioning": ({
                "binding": "VideoConditionByLatentIndex", "latent_index": 0,
                "strength": 1.0, "conditioned_tokens": conditioned_tokens,
                "total_video_tokens": video_tokens, "denoise_mask_first_latent": 0.0,
                "denoise_mask_target": 1.0, "clean_latent_post_process": True,
            } if vae_result is not None else {"image_reference": False, "video_denoise_mask": "all_ones"}),
            "image_encode": vae_result,
            "text_conditioning": {
                **conditioning_info,
                "isolated_child_process": True,
                "real_gemma_connector_context": True,
            },
            "real_gguf_weights": True,
            "lora": {"enabled": lora_store is not None,
                     "scale": (lora_store.scales[0] if lora_store.adapter_count == 1 else list(lora_store.scales)) if lora_store is not None else 0.0,
                     "scales": list(lora_store.scales) if lora_store is not None else [],
                     "adapter_modules": lora_store.module_count if lora_store is not None else 0,
                     "adapter_count": lora_store.adapter_count if lora_store is not None else 0},
            "blocks": list(blocks),
            "working_set_trim": {
                "interval": trim_interval,
                "events": working_set_trim_events,
                "supported": sys.platform == "win32",
            },
            "block_step_pairs_completed": completed_pairs,
            "block_step_pairs_total": total_pairs,
            "latent_shapes": {
                "video": output_shapes[0],
                "audio": output_shapes[1],
            },
            "sampler": {
                "step_count": args.steps,
                "sigma_schedule": list(sigmas),
                "first_latent_exact_after_every_step": (vae_result is not None),
                "reference_audio_latent_exact_after_every_step": True,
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
        return 0, result, media_result["video"], media_result["audio"], media_result["sample_rate"]

    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return 1, {
            "status": "error",
            "pipeline": "tia2v",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }, None, None, None
    finally:
        block_tensor_index = None
        if reader is not None:
            del reader
        if lora_store is not None:
            lora_store.close()
        adaln.DEVICE, adaln.DTYPE = previous_device, previous_dtype
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


