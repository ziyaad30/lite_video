# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
"""Isolated real-WAV audio-reference lip-sync test for reusable T2V."""
import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from management.settings import AUDIO_VAE
from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig
from pipelines.runtime.generation import _ffmpeg_executable
from VAE.standalone_audio_vae.runtime import StandaloneAudioVAE
from VAE.standalone_video_vae.runtime import StandaloneVideoVAE

FPS = 24.0
WIDTH, HEIGHT, STEPS = 512, 288, 2
DEFAULT_PROMPT = "The person speaks the audio with accurate lip sync."
OUTPUT = Path("outputs/generated/audio_reference_lipsync.mp4")
AUDIO_DECODE_RATE = 44100


def progress(event, started):
    elapsed = time.perf_counter() - started
    if event.get("event") == "stage":
        print(f"\n[{event.get('stage', 'working')}] {elapsed:.1f}s", flush=True)
    elif event.get("event") == "block_progress":
        done, total = event.get("completed_pairs", 0), max(1, event.get("total_pairs", 1))
        print(f"\rSampling {100*done/total:5.1f}% | pass {event.get('pass', 1)}/2 | step {event.get('step')}/{event.get('steps')} | block {event.get('last_block')} | {elapsed:.1f}s", end="", flush=True)


def encode_reference(path):
    ffmpeg = _ffmpeg_executable()
    decoded = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-f", "f32le",
         "-acodec", "pcm_f32le", "-ar", str(AUDIO_DECODE_RATE), "-ac", "2", "pipe:1"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    samples = np.frombuffer(decoded.stdout, dtype="<f4")
    if samples.size < 8192 or samples.size % 2:
        raise RuntimeError("audio_reference_too_short_or_invalid")
    waveform = torch.from_numpy(samples.copy().reshape(-1, 2).T).unsqueeze(0)
    sample_count = int(waveform.shape[-1])
    vae = StandaloneAudioVAE(str(AUDIO_VAE), device="cuda")
    try:
        latents = vae.encode(waveform, sample_rate=AUDIO_DECODE_RATE)
        if latents.ndim != 4 or not torch.isfinite(latents).all():
            raise RuntimeError("audio_reference_encoding_invalid")
        latents = latents.detach().to(device="cpu", dtype=torch.float32).contiguous()
    finally:
        vae.close()
    del vae, waveform
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return latents, sample_count / AUDIO_DECODE_RATE, sample_count


def decode_video_and_mux(video_latents, audio_latents, output_path, frames):
    vae = StandaloneVideoVAE(str(T2VPipelineConfig().video_vae), allow_tiled_fallback=True)
    try:
        video = vae.decode(video_latents)
        torch.cuda.synchronize()
    finally:
        vae.close()
    if list(video.shape) != [1, frames, HEIGHT, WIDTH, 3]:
        raise RuntimeError(f"video_vae_output_shape_invalid:{list(video.shape)}")
    pixels = video[0].detach().to("cpu", dtype=torch.float32).clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    del video
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # Decode Sulphur's generated audio latent separately after the Video VAE
    # has closed, following the project's strict sequential VAE residency rule.
    audio_vae = StandaloneAudioVAE(str(AUDIO_VAE), device="cuda")
    try:
        generated_audio = audio_vae.decode(audio_latents)
        generated_sample_rate = audio_vae.output_sample_rate
        generated_audio = generated_audio.detach().to("cpu", dtype=torch.float32).contiguous()
    finally:
        audio_vae.close()
    if generated_audio.ndim != 3 or generated_audio.shape[0] != 1 or generated_audio.shape[1] not in (1, 2):
        raise RuntimeError(f"generated_audio_shape_invalid:{list(generated_audio.shape)}")
    ffmpeg = _ffmpeg_executable()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    silent = output_path.with_name(output_path.stem + ".video_only.mp4")
    generated_wav = output_path.with_name(output_path.stem + ".generated_audio.wav")
    audio_write = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "f32le",
         "-ar", str(generated_sample_rate), "-ac", str(generated_audio.shape[1]),
         "-i", "pipe:0", "-c:a", "pcm_s16le", str(generated_wav)],
        input=generated_audio[0].numpy().T.reshape(-1).astype("<f4", copy=False).tobytes(),
        capture_output=True,
    )
    if audio_write.returncode or not generated_wav.is_file():
        raise RuntimeError("generated_audio_wav_write_failed:" + audio_write.stderr.decode("utf-8", "replace")[-240:])
    del generated_audio
    gc.collect()
    enc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0",
         "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-pix_fmt", "yuv420p", str(silent)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        enc.stdin.write(pixels.tobytes())
        enc.stdin.close()
        err, code = enc.stderr.read(), enc.wait()
    except Exception:
        enc.kill()
        enc.wait()
        raise
    if code:
        raise RuntimeError("video_encode_failed:" + err.decode("utf-8", "replace")[-240:])
    mux = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(generated_wav),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
         "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(output_path)],
        capture_output=True, text=True,
    )
    silent.unlink(missing_ok=True)
    generated_wav.unlink(missing_ok=True)
    if mux.returncode or not output_path.is_file():
        raise RuntimeError("generated_audio_mux_failed:" + mux.stderr[-240:])
    return {
        "path": str(output_path), "bytes": output_path.stat().st_size,
        "video_frames": frames, "width": WIDTH, "height": HEIGHT, "fps": FPS,
        "audio_source": "sulphur_generated_audio_latents",
        "audio_is_original_reference": False,
        "generated_audio_sample_rate": generated_sample_rate,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate video conditioned on a real reference audio file.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--audio_ref", required=True, help="Path to reference WAV/audio file.")
    parser.add_argument("--output", default=None,
                        help="Optional output MP4 path; default uses a unique timestamped filename.")
    args = parser.parse_args()
    audio_path = Path(args.audio_ref).expanduser()
    if not audio_path.is_file():
        raise FileNotFoundError(str(audio_path))

    started = time.perf_counter()
    print("[audio-ref] Encoding supplied audio with standalone Audio VAE.", flush=True)
    audio_latents, audio_seconds, audio_samples = encode_reference(audio_path)
    target_frames = max(1, round(audio_seconds * FPS))
    # Causal video VAE output geometry is 8*n+1 frames.
    frames = max(1, round((target_frames - 1) / 8) * 8 + 1)
    video_seconds = (frames - 1) / FPS
    if abs(video_seconds - audio_seconds) > 8.0 / FPS:
        raise RuntimeError("audio_video_duration_alignment_out_of_range")

    config = T2VPipelineConfig(width=WIDTH, height=HEIGHT, num_frames=frames,
                               frame_rate=FPS, num_inference_steps=STEPS)
    pipe = T2VPipeline(config)
    print(f"[audio-ref] {frames} frames ({video_seconds:.3f}s), audio latents {list(audio_latents.shape)}, {WIDTH}x{HEIGHT}, {STEPS} steps.", flush=True)
    result = pipe(
        args.prompt, width=WIDTH, height=HEIGHT, num_frames=frames, frame_rate=FPS,
        num_inference_steps=STEPS, output_type="pt", return_latents=True,
        decode_output=False, audio_latent_count=int(audio_latents.shape[2]),
        audio_reference_latents=audio_latents,
        progress_callback=lambda event: progress(event, started),
    )
    if result.get("status") != "ok":
        raise RuntimeError(result.get("error", "audio_reference_generation_failed"))
    sampler_info = result.get("sampler", {})
    if (sampler_info.get("audio_reference_noise_mask") != "all_zero"
            or sampler_info.get("audio_reference_preserved_in_conditioning") is not True
            or sampler_info.get("audio_reference_masked_input") != "reference_plus_sigma_fixed_noise"
            or sampler_info.get("audio_reference_sampler_output") != "generated_audio_from_video_conditioned_second_pass"
            or sampler_info.get("audio_reference_sampling_passes") != 2
            or sampler_info.get("video_conditioning_noise_mask") != "all_zero"
            or sampler_info.get("reference_lane_timestep") != 0.0):
        raise RuntimeError("two_pass_audio_reference_contract_failed")
    generated_audio_latents = result["latents"]["audio"]
    if not torch.isfinite(generated_audio_latents).all():
        raise RuntimeError("generated_audio_latents_non_finite")
    if torch.equal(generated_audio_latents, audio_latents):
        raise RuntimeError("generated_audio_latents_unexpectedly_equal_reference")
    # Pass 1 preserves reference audio while generating video. Pass 2 freezes
    # that video conditioning latent and denoises a fresh audio latent through
    # the same joint AV transformer; only this generated audio is muxed.
    output_path = (
        Path(args.output).expanduser()
        if args.output else
        Path("outputs/generated") / f"audio_reference_lipsync_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    )
    print("\n[audio-ref] Decoding generated video and Sulphur-generated audio.", flush=True)
    media = decode_video_and_mux(result["latents"]["video"], generated_audio_latents, output_path, frames)
    print(json.dumps({
        "status": "ok", "test": "real_audio_reference_lipsync",
        "prompt": args.prompt, "audio_reference": str(audio_path.resolve()),
        "audio_output": "sulphur_generated_audio_conditioned_on_video",
        "audio_seconds": round(audio_seconds, 4), "audio_samples": audio_samples,
        "audio_latents": list(audio_latents.shape),
        "audio_reference_conditioning": "fixed_reference_latent_plus_sigma_fixed_noise",
        "audio_reference_noise_mask": "all_zero",
        "audio_reference_masked_input": "reference_plus_sigma_fixed_noise",
        "audio_sampler_output": "generated_audio_from_video_conditioned_second_pass",
        "audio_output_is_original_reference": False,
        "sampling_passes": 2,
        "video_frames": frames, "video_seconds": round(video_seconds, 4),
        "resolution": [WIDTH, HEIGHT], "steps": STEPS, "media": media,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }, separators=(",", ":")), flush=True)
    del generated_audio_latents, audio_latents, result, pipe
    gc.collect()


if __name__ == "__main__":
    main()
