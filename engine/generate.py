#!/usr/bin/env python
"""End-to-end LTX-2.3 T2V diagnostic: real conditioning, sampling, both VAEs, and MP4 mux.

Gemma runs in an isolated child. Transformer sampling completes and unloads
before the Video VAE is loaded; the Video VAE closes before Audio VAE loading.
The final MP4 is verified to contain both video and audio streams.
"""
from __future__ import annotations

import gc
import io
import json
import os
import multiprocessing as mp
import sys
import time
import shutil
import subprocess
import tempfile
import wave
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import (
    LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE,
)
from engine.runtime.inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from engine.runtime.test_gguf_transformer_input_projection import read_config, project
import engine.runtime.test_gguf_adaln_timestep as adaln
from engine.runtime.test_gguf_adaln_timestep import index_tensors, run_adaln
from engine.runtime.ltx_video_rope import make_video_patch_position_grid, video_split_rope_frequencies
from engine.runtime.test_gguf_audio_block_prefix import audio_position_bounds, audio_split_rope
from engine.runtime.test_gguf_bidirectional_av_cross_attention import temporal_bounds
from engine.runtime.test_gguf_sequential_paired_stream import (
    DEFAULT_GGUF, VIDEO_WIDTH, AUDIO_WIDTH, execute_block,
    snapshot, finite, ram_snapshot, trim_working_set,
)

FRAMES, FPS, WIDTH, HEIGHT = 73, 24.0, 512, 288
OUTPUT_DIR = ROOT / "outputs" / "debugging"
# Edit this value to choose a diagnostic run from 2 through 8 steps.
TEST_STEPS = 2
BASE_SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)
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
        import traceback
        traceback.print_exc(file=sys.stderr)
        try:
            send_conn.send(("error", type(exc).__name__, str(exc)[:240]))
        except Exception:
            pass
    finally:
        send_conn.close()


def run_conditioning_isolated(prompt, gemma_path, projection_path, gguf_path,
                              gpu_layers):
    from engine.prompt_cache import cache_key, load_conditioning, save_conditioning

    key = cache_key(prompt, gemma_path, projection_path, gguf_path, gpu_layers)
    cached = load_conditioning(key)
    if cached is not None:
        context_array, mask_array = cached
        print("[prompt-cache] HIT: loaded final prepared conditioning.", file=sys.stderr, flush=True)
        return context_array, mask_array, {
            "context_shape": list(context_array.shape),
            "mask_shape": list(mask_array.shape),
            "context_finite": bool(np.isfinite(context_array).all()),
            "mask_all_valid": bool(mask_array.all()),
            "cache_hit": True,
        }

    print("[prompt-cache] MISS: preparing prompt with Gemma.", file=sys.stderr, flush=True)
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
    try:
        save_conditioning(key, context_array, mask_array)
        print("[prompt-cache] Saved final prepared conditioning.", file=sys.stderr, flush=True)
    except Exception as exc:
        # Cache persistence is an optimization; a disk/cache error must not
        # prevent an otherwise valid generation from proceeding.
        print(f"[prompt-cache] WARNING: cache save skipped: {type(exc).__name__}: {str(exc)[:160]}",
              file=sys.stderr, flush=True)
    info["cache_hit"] = False
    return context_array, mask_array, info


def parse_blocks(value):
    blocks = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if (not blocks or len(set(blocks)) != len(blocks)
            or any(block < 0 or block >= 48 for block in blocks)):
        raise ValueError("invalid_block_list")
    return blocks


def make_sigma_schedule(steps):
    if isinstance(steps, bool) or int(steps) != steps or steps <= 0:
        raise ValueError("steps_must_be_positive_integer")
    return tuple(float(v) for v in np.interp(
        np.linspace(0.0, 8.0, int(steps) + 1), np.arange(9, dtype=np.float64),
        np.asarray(BASE_SIGMAS, dtype=np.float64),
    ))


def output_timestep_embedding(tensors, prefix, width, timestep):
    embedded = adaln.sinusoidal_timestep(timestep)
    hidden = adaln.linear_from_tensors(embedded, tensors, prefix, "linear_1")
    del embedded
    hidden = torch.nn.functional.silu(hidden)
    result = adaln.linear_from_tensors(hidden, tensors, prefix, "linear_2")
    del hidden
    if tuple(result.shape) != (1, width) or not finite(result):
        raise RuntimeError("output_timestep_embedding_invalid:" + prefix)
    return result[:, None, :]


def output_head(hidden, embedding, tensors, modality, width, eps):
    table_name, projection = (("scale_shift_table", "proj_out") if modality == "video"
                              else ("audio_scale_shift_table", "audio_proj_out"))
    table = adaln.stage_f16(tensors[table_name])
    weight = adaln.stage_f16(tensors[projection + ".weight"])
    bias = adaln.stage_f16(tensors[projection + ".bias"]).reshape(-1)
    if tuple(table.shape) != (2, width) or tuple(weight.shape) != (128, width) or tuple(bias.shape) != (128,):
        raise RuntimeError("output_head_shape_mismatch:" + modality)
    shift = table[0][None, None, :] + embedding
    scale = table[1][None, None, :] + embedding
    normalized = torch.nn.functional.layer_norm(hidden, (width,), eps=eps)
    velocity = torch.nn.functional.linear(normalized * (1.0 + scale) + shift, weight, bias)
    del table, weight, bias, shift, scale, normalized
    if not finite(velocity):
        raise RuntimeError("output_head_non_finite:" + modality)
    return velocity


def _ffmpeg_executable():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("ffmpeg_not_found_install_ffmpeg_or_imageio_ffmpeg") from exc


def _write_joined_media(frames, waveform, sample_rate, output_path):
    frames = frames.detach().to(device="cpu", dtype=torch.float32).contiguous()
    waveform = waveform.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if frames.ndim != 5 or frames.shape[0] != 1 or frames.shape[-1] != 3:
        raise RuntimeError(f"decoded_video_shape_invalid:{tuple(frames.shape)}")
    if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] != 2:
        raise RuntimeError(f"decoded_audio_shape_invalid:{tuple(waveform.shape)}")
    if not bool(torch.isfinite(frames).all()) or not bool(torch.isfinite(waveform).all()):
        raise RuntimeError("decoded_media_non_finite")
    _, frame_count, height, width, _ = frames.shape
    pixels = frames[0].clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    audio = waveform[0].clamp(-1, 1).mul(32767).round().to(torch.int16).numpy()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_executable()
    with tempfile.TemporaryDirectory(prefix="ltx23_media_") as temp_dir:
        silent_video = Path(temp_dir) / "video_only.mp4"
        audio_wav = Path(temp_dir) / "audio.wav"
        encode_cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(FPS), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(silent_video),
        ]
        encoder = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            encoder.stdin.write(pixels.tobytes())
            encoder.stdin.close()
            stderr = encoder.stderr.read()
            code = encoder.wait()
        except Exception:
            encoder.kill()
            encoder.wait()
            raise
        if code:
            raise RuntimeError("video_encode_failed:" + stderr.decode("utf-8", "replace")[-300:])
        with wave.open(str(audio_wav), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(int(sample_rate))
            wav.writeframes(audio.T.copy().tobytes())
        mux = subprocess.run([
            ffmpeg, "-y", "-loglevel", "error", "-i", str(silent_video),
            "-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(output_path),
        ], capture_output=True, text=True)
        if mux.returncode:
            raise RuntimeError("audio_video_mux_failed:" + mux.stderr[-300:])
    probe = subprocess.run([ffmpeg, "-i", str(output_path), "-hide_banner"],
                           capture_output=True, text=True)
    if not output_path.is_file() or output_path.stat().st_size < 1024:
        raise RuntimeError("muxed_output_missing_or_too_small")
    if "Video:" not in probe.stderr or "Audio:" not in probe.stderr:
        raise RuntimeError("muxed_output_missing_video_or_audio_stream")
    return {
        "path": str(output_path), "bytes": output_path.stat().st_size,
        "video_frames": int(frame_count), "width": int(width), "height": int(height),
        "fps": FPS, "audio_sample_rate": int(sample_rate), "audio_channels": 2,
        "audio_samples": int(audio.shape[-1]), "video_stream": True, "audio_stream": True,
    }


def decode_latents_and_mux(video_latent, audio_latent, output_path):
    from VAE.standalone_video_vae.runtime import StandaloneVideoVAE
    from VAE.standalone_audio_vae.runtime import StandaloneAudioVAE
    video_vae = audio_vae = frames = waveform = None
    try:
        video_vae = StandaloneVideoVAE(str(VIDEO_VAE), allow_tiled_fallback=True)
        frames = video_vae.decode(video_latent)
        torch.cuda.synchronize()
        video_shape = list(frames.shape)
        if video_shape != [1, FRAMES, HEIGHT, WIDTH, 3]:
            raise RuntimeError(f"video_vae_output_shape_invalid:{video_shape}")
        video_vae.close()
        video_vae = None
        del video_latent
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        audio_vae = StandaloneAudioVAE(str(AUDIO_VAE), device="cuda")
        waveform = audio_vae.decode(audio_latent)
        torch.cuda.synchronize()
        sample_rate = audio_vae.output_sample_rate
        audio_shape = list(waveform.shape)
        if len(audio_shape) != 3 or audio_shape[0] != 1 or audio_shape[1] != 2:
            raise RuntimeError(f"audio_vae_output_shape_invalid:{audio_shape}")
        audio_vae.close()
        audio_vae = None
        del audio_latent
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        mux_info = _write_joined_media(frames, waveform, sample_rate, output_path)
        return {
            "video_vae": {"status": "ok", "shape": video_shape},
            "audio_vae": {"status": "ok", "shape": audio_shape, "sample_rate": sample_rate},
            "mux": mux_info,
        }
    finally:
        if video_vae is not None:
            video_vae.close()
        if audio_vae is not None:
            audio_vae.close()
        del frames, waveform
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--frames", type=int, default=73)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--output", default=str(OUTPUT_DIR / "ltx23_debug_generation.mp4"))
    args = parser.parse_args()
    steps = int(args.steps)
    global FRAMES, FPS, WIDTH, HEIGHT
    FRAMES, FPS, WIDTH, HEIGHT = int(args.frames), float(args.fps), int(args.width), int(args.height)
    if steps <= 0:
        raise ValueError("steps_must_be_positive")
    if min(FRAMES, WIDTH, HEIGHT) <= 0 or FPS <= 0:
        raise ValueError("video_geometry_must_be_positive")
    if FRAMES < 9 or FRAMES > 481 or (FRAMES - 9) % 8:
        raise ValueError("frames_must_be_9_plus_8k_between_9_and_481")
    if WIDTH % 32 or HEIGHT % 32:
        raise ValueError("width_and_height_must_be_multiples_of_32")
    started = time.perf_counter()
    reader = None
    print(json.dumps({"event":"stage","stage":"conditioning","progress":0.02}),file=sys.stderr,flush=True)
    try:
        ffmpeg_path = _ffmpeg_executable()
        encoder_check = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True, text=True,
        )
        if encoder_check.returncode != 0 or "libx264" not in encoder_check.stdout:
            raise RuntimeError("ffmpeg_libx264_encoder_unavailable")
        blocks = parse_blocks(args.blocks)
        sigmas = make_sigma_schedule(steps)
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
        print(json.dumps({"event":"stage","stage":"sampling","progress":0.08}),file=sys.stderr,flush=True)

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
        video_sample, audio_sample = video_latent, audio_latent
        if not finite(video_latent, audio_latent):
            raise RuntimeError("initial_noise_non_finite")
        video_tokens_in = video_latent.permute(0, 2, 3, 4, 1).reshape(1, video_tokens, 128)
        audio_tokens_in = audio_latent.permute(0, 2, 1, 3).reshape(1, audio_tokens, 128)
        video = project(video_tokens_in, tensors["patchify_proj.weight"],
                        tensors["patchify_proj.bias"], device)
        audio = project(audio_tokens_in, tensors["audio_patchify_proj.weight"],
                        tensors["audio_patchify_proj.bias"], device)
        del video_tokens_in, audio_tokens_in, video_latent, audio_latent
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

        input_tensors = {
            name: tensors[name] for name in (
                "patchify_proj.weight", "patchify_proj.bias",
                "audio_patchify_proj.weight", "audio_patchify_proj.bias",
            )
        }
        norm_eps = float(config.get("norm_eps", 1e-6))
        torch.cuda.synchronize(device)
        max_peak_allocated = 0
        max_peak_reserved = 0
        max_matrix_bytes = 0
        min_free_bytes = int(torch.cuda.mem_get_info()[0])
        completed_pairs = 0
        total_pairs = len(blocks) * steps
        step_summaries = []
        output_finite = True
        latents_updated = False

        for step_index, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:]), 1):
            video_tokens_in = video_sample.permute(0, 2, 3, 4, 1).reshape(1, video_tokens, 128)
            audio_tokens_in = audio_sample.permute(0, 2, 1, 3).reshape(1, audio_tokens, 128)
            video = project(video_tokens_in, input_tensors["patchify_proj.weight"],
                            input_tensors["patchify_proj.bias"], device)
            audio = project(audio_tokens_in, input_tensors["audio_patchify_proj.weight"],
                            input_tensors["audio_patchify_proj.bias"], device)
            del video_tokens_in, audio_tokens_in
            if not finite(video, audio):
                raise RuntimeError(f"input_projection_non_finite_step:{step_index}")

            specs = {
                "video_main": ("adaln_single", VIDEO_WIDTH, 9, sigma * tscale),
                "audio_main": ("audio_adaln_single", AUDIO_WIDTH, 9, sigma * tscale),
                "video_prompt": ("prompt_adaln_single", VIDEO_WIDTH, 2, sigma * tscale),
                "audio_prompt": ("audio_prompt_adaln_single", AUDIO_WIDTH, 2, sigma * tscale),
                "video_av": ("av_ca_video_scale_shift_adaln_single", VIDEO_WIDTH, 4, sigma * tscale),
                "audio_av": ("av_ca_audio_scale_shift_adaln_single", AUDIO_WIDTH, 4, sigma * tscale),
                "a2v_gate": ("av_ca_a2v_gate_adaln_single", VIDEO_WIDTH, 1, sigma * tscale * av_factor),
                "v2a_gate": ("av_ca_v2a_gate_adaln_single", AUDIO_WIDTH, 1, sigma * tscale * av_factor),
            }
            outputs = {label: run_adaln(tensors, prefix, width, coeff, timestep)
                       for label, (prefix, width, coeff, timestep) in specs.items()}
            v_t = outputs["video_main"].expand(1, video_tokens, 9, VIDEO_WIDTH)
            a_t = outputs["audio_main"].expand(1, audio_tokens, 9, AUDIO_WIDTH)
            v_av_scale_t = outputs["video_av"].reshape(1, 1, 4 * VIDEO_WIDTH)
            a_av_scale_t = outputs["audio_av"].reshape(1, 1, 4 * AUDIO_WIDTH)
            v_av_gate_t = outputs["a2v_gate"].reshape(1, 1, VIDEO_WIDTH)
            a_av_gate_t = outputs["v2a_gate"].reshape(1, 1, AUDIO_WIDTH)
            video_output_embedding = output_timestep_embedding(tensors, "adaln_single", VIDEO_WIDTH, sigma * tscale)
            audio_output_embedding = output_timestep_embedding(tensors, "audio_adaln_single", AUDIO_WIDTH, sigma * tscale)
            torch.cuda.synchronize(device)
            baseline_allocated = snapshot()["allocated_bytes"]
            safety_bytes = args.safety_free_mib * 1024 * 1024
            torch.cuda.reset_peak_memory_stats(device)

            for position, block in enumerate(blocks, 1):
                video, audio, matrix_bytes = execute_block(
                    reader, block, video, audio, v_context, a_context,
                    v_t, a_t, v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t,
                    video_grid, audio_rope, video_cross_rope, device, dtype, safety_bytes,
                    v_prompt_t=outputs["video_prompt"], a_prompt_t=outputs["audio_prompt"],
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
                    raise RuntimeError(f"block_gpu_release_failed:step={step_index},block={block}")
                if not finite(video, audio):
                    raise RuntimeError(f"block_output_non_finite:step={step_index},block={block}")
                completed_pairs += 1
                if not trim_working_set() and sys.platform == "win32":
                    raise RuntimeError("working_set_trim_failed")
                # Emit progress after every completed transformer block.
                print(json.dumps({
                        "event": "block_progress", "step": step_index, "steps": steps,
                        "completed_pairs": completed_pairs, "total_pairs": total_pairs,
                        "completed_blocks": position, "total_blocks": len(blocks),
                        "last_block": block, "allocated_bytes": after["allocated_bytes"],
                        "reserved_bytes": after["reserved_bytes"], "free_bytes": after["free_bytes"],
                        "peak_allocated_bytes": max_peak_allocated,
                        "peak_reserved_bytes": max_peak_reserved,
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                }, separators=(",", ":")), file=sys.stderr, flush=True)
                torch.cuda.reset_peak_memory_stats(device)

            video_velocity_tokens = output_head(video, video_output_embedding, tensors, "video", VIDEO_WIDTH, norm_eps)
            audio_velocity_tokens = output_head(audio, audio_output_embedding, tensors, "audio", AUDIO_WIDTH, norm_eps)
            video_velocity = video_velocity_tokens.reshape(
                video_shape[0], video_shape[2], video_shape[3], video_shape[4], 128
            ).permute(0, 4, 1, 2, 3).contiguous()
            audio_velocity = audio_velocity_tokens.reshape(
                audio_shape[0], audio_shape[2], audio_shape[1], audio_shape[3]
            ).permute(0, 2, 1, 3).contiguous()
            if tuple(video_velocity.shape) != video_shape or tuple(audio_velocity.shape) != audio_shape:
                raise RuntimeError(f"output_unpatchify_shape_mismatch:step={step_index}")
            video_x0 = video_sample - sigma * video_velocity
            audio_x0 = audio_sample - sigma * audio_velocity
            video_next = video_sample + ((video_sample - video_x0) / sigma) * (sigma_next - sigma)
            audio_next = audio_sample + ((audio_sample - audio_x0) / sigma) * (sigma_next - sigma)
            step_finite = finite(video_velocity, audio_velocity, video_x0, audio_x0, video_next, audio_next)
            if not step_finite:
                raise RuntimeError(f"denoising_step_non_finite:{step_index}")
            step_changed = (not torch.equal(video_next, video_sample)
                            and not torch.equal(audio_next, audio_sample))
            if not step_changed:
                raise RuntimeError(f"denoising_step_latents_unchanged:{step_index}")
            output_finite = output_finite and step_finite
            latents_updated = latents_updated or step_changed
            step_checksum = float(video_next.float().sum().item() + audio_next.float().sum().item())
            if not np.isfinite(step_checksum):
                raise RuntimeError(f"denoising_step_checksum_non_finite:{step_index}")
            step_summaries.append({"step": step_index, "sigma": sigma, "sigma_next": sigma_next,
                                   "finite": step_finite, "video_audio_updated": step_changed,
                                   "checksum": round(step_checksum, 6)})
            del video, audio, video_velocity_tokens, audio_velocity_tokens
            del video_velocity, audio_velocity, video_x0, audio_x0
            del video_output_embedding, audio_output_embedding
            del v_t, a_t, v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t
            del outputs, specs
            video_sample, audio_sample = video_next, audio_next
            del video_next, audio_next
            torch.cuda.synchronize(device)
            if not finite(video_sample, audio_sample):
                raise RuntimeError(f"updated_latents_non_finite:{step_index}")

        checksum = float(video_sample.float().sum().item() + audio_sample.float().sum().item())
        output_shapes = [list(video_sample.shape), list(audio_sample.shape)]
        video_latent_cpu = video_sample.detach().to(device="cpu", dtype=torch.float32).contiguous()
        audio_latent_cpu = audio_sample.detach().to(device="cpu", dtype=torch.float32).contiguous()
        del video_sample, audio_sample, v_context, a_context
        del tensors, input_tensors, video_grid, video_rope, audio_bounds, audio_rope
        del video_cross_bounds, video_cross_rope, reader
        reader = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        cleanup = snapshot()
        print(json.dumps({"event":"stage","stage":"decoding","progress":0.88}),file=sys.stderr,flush=True)
        media_result = decode_latents_and_mux(video_latent_cpu, audio_latent_cpu, args.output)
        del video_latent_cpu, audio_latent_cpu
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        result = {
            "status": "ok" if output_finite and np.isfinite(checksum) and cleanup["allocated_bytes"] <= 16 * 1024 * 1024 else "error",
            "test": "real_input_conditioned_video_audio_generation",
            "conditioning": {
                **conditioning_info,
                "isolated_child_process": True,
                "child_exited_before_transformer_reader_open": conditioning_process_exited,
                "llama_cpp_absent_in_transformer_process": True,
            },
            "media": media_result,
            "ffmpeg": Path(ffmpeg_path).name,
            "real_gguf_weights": True,
            "production_geometry": {
                "video_latent": list(video_shape), "video_tokens": video_tokens,
                "audio_latent": list(audio_shape), "audio_tokens": audio_tokens,
                "video_latent_final": output_shapes[0], "audio_latent_final": output_shapes[1],
                "fps": FPS, "width": WIDTH, "height": HEIGHT,
            },
            "real_inputs": [
                "gaussian_video_audio_latents", "video_audio_input_projections",
                "video_self_rope", "audio_self_rope", "video_cross_rope",
                "all_eight_real_adaln_paths", "real_gemma_projection_connector_context",
                "real_video_audio_output_heads", "real_output_timestep_embeddings",
            ],
            "sampler": {"steps": steps, "sigma_schedule": list(sigmas),
                "canonical_eight_step_schedule": steps == 8,
                "schedule_method": "piecewise_linear_resample_of_canonical_distilled_schedule",
                "cfg": False, "norm_eps": norm_eps,
                "all_steps_finite": output_finite, "all_steps_updated_both_modalities": latents_updated,
                "step_summaries": step_summaries},
            "block_step_pairs_completed": completed_pairs,
            "block_step_pairs_total": total_pairs,
            "output_shapes": output_shapes,
            "output_finite": output_finite,
            "latent_update_verified": latents_updated,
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
        import traceback
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({
            "status": "error",
            "test": "real_input_conditioned_video_audio_generation",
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
