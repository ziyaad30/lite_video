"""Shared conditioning, scheduling, output-head, and media helpers.

The T2V and I2V public pipelines use these components directly. This module
contains no CLI entry point and has no dependency on the engine package.
"""
from __future__ import annotations

import gc
import io
import multiprocessing as mp
import shutil
import subprocess
import sys
import tempfile
import wave
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import numpy as np
import torch

from . import adaln_timestep as adaln
from .sequential_paired_stream import finite

BASE_SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)
DEFAULT_BLOCKS = ",".join(str(i) for i in range(48))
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
                              gpu_layers, *, use_cache=True):
    from pipelines.runtime.prompt_cache import cache_key, load_conditioning, save_conditioning

    key = cache_key(prompt, gemma_path, projection_path, gguf_path, gpu_layers)
    if use_cache:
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

    print("[prompt-cache] " + ("MISS" if use_cache else "BYPASS") +
          ": preparing prompt with Gemma.", file=sys.stderr, flush=True)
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
    if use_cache:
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

def make_ltx_sigma_schedule(steps, video_tokens, max_shift=4.0, base_shift=1.5, terminal=0.1):
    """Match ComfyUI's native LTXVScheduler for externally conditioned I2V."""
    if isinstance(steps, bool) or int(steps) != steps or steps <= 0:
        raise ValueError("steps_must_be_positive_integer")
    if isinstance(video_tokens, bool) or int(video_tokens) != video_tokens or video_tokens <= 0:
        raise ValueError("video_tokens_must_be_positive_integer")
    if not 0.0 <= float(terminal) < 1.0:
        raise ValueError("terminal_must_be_between_zero_and_one")
    slope = (float(max_shift) - float(base_shift)) / (4096.0 - 1024.0)
    shift = int(video_tokens) * slope + (float(base_shift) - slope * 1024.0)
    base = np.linspace(1.0, 0.0, int(steps) + 1, dtype=np.float64)
    nonzero = base != 0.0
    base[nonzero] = np.exp(shift) / (
        np.exp(shift) + (1.0 / base[nonzero] - 1.0)
    )
    values = base[nonzero]
    one_minus = 1.0 - values
    if len(values) < 2 or one_minus[-1] <= 0.0:
        return tuple(float(v) for v in base)
    scale = one_minus[-1] / (1.0 - float(terminal))
    base[nonzero] = 1.0 - one_minus / scale
    return tuple(float(v) for v in base)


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


def _write_joined_media(frames, waveform, sample_rate, output_path, fps: float):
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
            "-framerate", str(float(fps)), "-i", "pipe:0", "-an",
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
        "fps": float(fps), "audio_sample_rate": int(sample_rate), "audio_channels": 2,
        "audio_samples": int(audio.shape[-1]), "video_stream": True, "audio_stream": True,
    }


def decode_latents(video_latent, audio_latent, output_path=None, *, video_vae_path, audio_vae_path, frames_count, width, height, fps):
    from VAE.standalone_video_vae.runtime import StandaloneVideoVAE
    from VAE.standalone_audio_vae.runtime import StandaloneAudioVAE
    video_vae = audio_vae = frames = waveform = None
    try:
        video_vae = StandaloneVideoVAE(str(video_vae_path), allow_tiled_fallback=True)
        frames = video_vae.decode(video_latent)
        torch.cuda.synchronize()
        video_shape = list(frames.shape)
        if video_shape != [1, frames_count, height, width, 3]:
            raise RuntimeError(f"video_vae_output_shape_invalid:{video_shape}")
        video_vae.close()
        video_vae = None
        del video_latent
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        audio_vae = StandaloneAudioVAE(str(audio_vae_path), device="cuda")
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
        video_cpu = frames.detach().to(device="cpu", dtype=torch.float32).contiguous()
        audio_cpu = waveform.detach().to(device="cpu", dtype=torch.float32).contiguous()
        mux_info = (
            _write_joined_media(video_cpu, audio_cpu, sample_rate, output_path, fps)
            if output_path is not None else None
        )
        return {
            "video_vae": {"status": "ok", "shape": video_shape},
            "audio_vae": {"status": "ok", "shape": audio_shape, "sample_rate": sample_rate},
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

