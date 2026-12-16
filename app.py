from __future__ import annotations

import logging
import math
import multiprocessing as mp
import queue
import random
import secrets
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image
from werkzeug.utils import secure_filename

from pipelines.t2v_pipeline import T2VPipelineConfig, T2VPipeline
from pipelines.i2v_pipeline import I2VPipeline, I2VPipelineConfig
from pipelines.runtime.generation import _ffmpeg_executable
from pipelines.runtime.session import PipelineCancelledError

REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = REPO_ROOT / "outputs"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

# Keep Werkzeug warnings/errors, but silence repetitive HTTP access logs.
logging.getLogger("werkzeug").setLevel(logging.WARNING)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["JSON_SORT_KEYS"] = False

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.RLock()
JOB_PROCESSES: dict[str, tuple[mp.Process, object]] = {}
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def seconds_to_ltx_frames(
    seconds: float,
    fps: int = 24,
    mode: str = "nearest",
    min_frames: int = 9,
    max_frames: int = 481,
) -> int:
    """Convert duration to the nearest valid LTX frame count (8n + 1)."""
    if not math.isfinite(float(seconds)) or seconds <= 0:
        raise ValueError("duration_must_be_positive")
    raw_frames = seconds * fps
    n_float = (raw_frames - 1) / 8.0
    if mode == "floor":
        n = math.floor(n_float)
    elif mode == "ceil":
        n = math.ceil(n_float)
    elif mode == "nearest":
        n = round(n_float)
    else:
        raise ValueError("invalid_duration_rounding_mode")
    frames = 8 * max(0, n) + 1
    return max(min_frames, min(max_frames, frames))


def _job_cancel_requested(job_id: str) -> bool:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return bool(job and job.get("cancel_requested"))


def _update_job(job_id: str, **values) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            job.update(values)


def _progress_callback(job_id: str, started: float, sampling_started: list):
    def emit(event: dict) -> None:
        event_type = event.get("event")
        now = time.perf_counter()
        elapsed = now - started
        update = {"elapsed_seconds": elapsed}

        if event_type == "stage":
            stage = str(event.get("stage", "working"))
            update["stage"] = stage
            if stage in {"sampling", "i2v_sampling"}:
                sampling_started[0] = now
                update["progress"] = 8.0
                update["eta_seconds"] = None
            elif stage in {"conditioning", "i2v_conditioning"}:
                update["progress"] = 0.0
                update["eta_seconds"] = None
            elif "decode" in stage or "decod" in stage:
                update["progress"] = 95.0
                update["eta_seconds"] = None
            elif "mux" in stage or "export" in stage:
                update["progress"] = 99.0
                update["eta_seconds"] = None

        elif event_type == "block_progress":
            completed = int(event.get("completed_pairs", 0) or 0)
            total = int(event.get("total_pairs", 0) or 0)
            if total > 0:
                fraction = min(1.0, max(0.0, completed / total))
                update["progress"] = 8.0 + 84.0 * fraction
                if completed > 0 and sampling_started[0] is not None:
                    sampling_elapsed = now - sampling_started[0]
                    update["eta_seconds"] = (
                        sampling_elapsed / completed * (total - completed)
                    )
                update["step"] = event.get("step")
                update["steps"] = event.get("steps")
                update["completed_pairs"] = completed
                update["total_pairs"] = total
                update["completed_blocks"] = event.get("completed_blocks")
                update["total_blocks"] = event.get("total_blocks")

        if update:
            _update_job(job_id, **update)

    return emit


def _validate_t2v_result(result: dict, output: Path, frames: int, width: int, height: int, steps: int):
    if result.get("status") != "ok":
        raise RuntimeError("pipeline_status_not_ok")
    conditioning = result.get("conditioning") or {}
    if conditioning.get("context_shape") != [1, 1024, 6144]:
        raise RuntimeError("real_gemma_context_invalid")
    if not conditioning.get("child_exited_before_transformer_reader_open"):
        raise RuntimeError("conditioning_worker_lifecycle_invalid")
    if not conditioning.get("llama_cpp_absent_in_transformer_process"):
        raise RuntimeError("llama_cpp_leaked_into_transformer_process")
    if result.get("block_step_pairs_completed") != 48 * steps:
        raise RuntimeError("t2v_block_step_pair_count_invalid")
    sampler = result.get("sampler") or {}
    if not sampler.get("all_steps_finite") or not sampler.get("all_steps_updated_both_modalities"):
        raise RuntimeError("sampler_validation_failed")
    media = result.get("media") or {}
    if not media.get("video_stream") or not media.get("audio_stream"):
        raise RuntimeError("muxed_media_missing_stream")
    if media.get("video_frames") != frames or media.get("width") != width or media.get("height") != height:
        raise RuntimeError("muxed_video_metadata_invalid")
    if float(media.get("fps", 0)) != 24.0:
        raise RuntimeError("muxed_video_fps_invalid")
    if Path(media.get("path", "")).resolve() != output.resolve():
        raise RuntimeError("muxed_output_path_mismatch")
    if not output.is_file() or output.stat().st_size < 1024:
        raise RuntimeError("muxed_output_missing_or_too_small")
    if result.get("video") is not None or result.get("audio") is not None:
        raise RuntimeError("path_output_should_not_return_decoded_tensors")
    if (result.get("video_vae") or {}).get("status") != "ok":
        raise RuntimeError("video_vae_decode_failed")
    if (result.get("audio_vae") or {}).get("status") != "ok":
        raise RuntimeError("audio_vae_decode_failed")


def _validate_i2v_result(result: dict, output: Path, steps: int):
    if result.get("status") != "ok" or result.get("pipeline") != "i2v":
        raise RuntimeError("i2v_pipeline_result_invalid")
    if not (result.get("text_conditioning") or {}).get("real_gemma_connector_context"):
        raise RuntimeError("real_gemma_conditioning_not_confirmed")
    if result.get("block_step_pairs_completed") != 48 * steps:
        raise RuntimeError("i2v_block_step_pair_count_invalid")
    conditioning = result.get("official_conditioning") or {}
    if conditioning.get("latent_index") != 0 or conditioning.get("denoise_mask_first_latent") != 0.0:
        raise RuntimeError("first_frame_conditioning_contract_invalid")
    if not (result.get("sampler") or {}).get("first_latent_exact_after_every_step"):
        raise RuntimeError("first_latent_not_pinned_exactly")
    media = result.get("media") or {}
    if not media.get("video_stream") or not media.get("audio_stream"):
        raise RuntimeError("i2v_mp4_missing_video_or_audio_stream")
    if Path(media.get("path", "")).resolve() != output.resolve():
        raise RuntimeError("i2v_output_path_mismatch")
    if not output.is_file() or output.stat().st_size < 1024:
        raise RuntimeError("i2v_mp4_output_missing_or_too_small")


def generate_t2v_video(prompt, width, height, frames, fps, steps, seed, output: Path, progress_callback, cancel_callback):
    config = T2VPipelineConfig(
        width=width,
        height=height,
        num_frames=frames,
        frame_rate=fps,
        num_inference_steps=steps,
        working_set_trim_interval=7,
        seed=seed,
        lora_path=None,
        lora_scale=1.0,
        safety_free_mib=512,
        output_dir=output.parent,
    )
    pipeline = T2VPipeline(config)
    result = pipeline(
        prompt,
        output_path=output,
        output_type="path",
        return_dict=True,
        return_latents=False,
        decode_output=True,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )
    _validate_t2v_result(result, output, frames, width, height, steps)
    return result


def generate_i2v_video(prompt, image: Path, width, height, frames, fps, steps, seed, output: Path, progress_callback, cancel_callback):
    if not image.is_file():
        raise FileNotFoundError(f"reference_image_not_found: {image}")
    config = I2VPipelineConfig(
        width=width,
        height=height,
        num_frames=frames,
        frame_rate=fps,
        num_inference_steps=steps,
        seed=seed,
        safety_free_mib=512,
        output_dir=output.parent,
    )
    pipeline = I2VPipeline(config)
    result = pipeline(
        prompt,
        image,
        output_path=output,
        output_type="path",
        return_dict=True,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )
    _validate_i2v_result(result, output, steps)
    return result


def generate_video(prompt, image, width, height, frames, fps, steps, seed, output, progress_callback, cancel_callback):
    if image is not None:
        return generate_i2v_video(
            prompt, image, width, height, frames, fps, steps, seed, output, progress_callback, cancel_callback
        )
    return generate_t2v_video(
        prompt, width, height, frames, fps, steps, seed, output, progress_callback, cancel_callback
    )


def _generation_process(job_id: str, params: dict, image_path: str | None,
                         event_queue, cancel_event) -> None:
    """Run one generation in an isolated process so Windows reclaims its RAM on exit."""
    output = OUTPUT_DIR / f"sulphur_{job_id}_{params['seed']}.mp4"
    started = time.perf_counter()
    sampling_started = [None]

    def emit(event: dict) -> None:
        try:
            event_queue.put(("progress", event))
        except Exception:
            pass

    try:
        _ffmpeg_executable()
        result = generate_video(
            params["prompt"], Path(image_path) if image_path else None,
            params["width"], params["height"], params["frames"], params["fps"],
            params["steps"], params["seed"], output, emit, cancel_event.is_set,
        )
        media = result.get("media") or {}
        if not output.is_file():
            raise RuntimeError("generated_mp4_not_found")
        event_queue.put(("completed", {
            "elapsed_seconds": time.perf_counter() - started,
            "media": {
                "width": media.get("width", params["width"]),
                "height": media.get("height", params["height"]),
                "frames": media.get("video_frames", params["frames"]),
                "fps": media.get("fps", params["fps"]),
                "bytes": output.stat().st_size,
            },
        }))
    except PipelineCancelledError:
        output.unlink(missing_ok=True)
        event_queue.put(("cancelled", {"elapsed_seconds": time.perf_counter() - started}))
    except Exception as exc:
        output.unlink(missing_ok=True)
        event_queue.put(("error", {
            "elapsed_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {str(exc)[:500]}",
        }))
    finally:
        # Drop all result references before the process exits. Process termination
        # is the final allocator boundary for CUDA, PyTorch, and native libraries.
        result = None


def _run_job(job_id: str, params: dict, image_path: Path | None):
    started = time.perf_counter()
    sampling_started = [None]
    callback = _progress_callback(job_id, started, sampling_started)
    event_queue = mp.get_context("spawn").Queue()
    cancel_event = mp.get_context("spawn").Event()
    process = mp.get_context("spawn").Process(
        target=_generation_process,
        args=(job_id, params, str(image_path) if image_path else None,
              event_queue, cancel_event),
        name=f"sulphur-generation-{job_id}",
        daemon=False,
    )
    terminal = None
    _update_job(job_id, status="running", started_at=started, stage="conditioning")
    with JOBS_LOCK:
        JOB_PROCESSES[job_id] = (process, cancel_event)

    try:
        process.start()
        while True:
            try:
                kind, payload = event_queue.get(timeout=0.25)
                if kind == "progress":
                    callback(payload)
                else:
                    terminal = (kind, payload)
                    break
            except queue.Empty:
                if not process.is_alive():
                    process.join()
                    break

        process.join()
        if terminal is None:
            terminal = ("error", {
                "elapsed_seconds": time.perf_counter() - started,
                "error": f"Generation worker exited without a result (exit code {process.exitcode}).",
            })

        kind, payload = terminal
        if kind == "completed":
            _update_job(
                job_id, status="completed", stage="completed", progress=0.0,
                eta_seconds=None, elapsed_seconds=payload["elapsed_seconds"],
                output_url=f"/outputs/sulphur_{job_id}_{params['seed']}.mp4",
                download_url=f"/outputs/sulphur_{job_id}_{params['seed']}.mp4?download=1",
                actual_seed=params["seed"], media=payload["media"],
            )
        elif kind == "cancelled":
            _update_job(
                job_id, status="cancelled", stage="cancelled", eta_seconds=None,
                elapsed_seconds=payload["elapsed_seconds"], error=None,
            )
        else:
            _update_job(
                job_id, status="error", stage="failed", eta_seconds=None,
                elapsed_seconds=payload["elapsed_seconds"], error=payload["error"],
            )
    except Exception as exc:
        if process.is_alive():
            cancel_event.set()
            process.join()
        _update_job(
            job_id, status="error", stage="failed", eta_seconds=None,
            elapsed_seconds=time.perf_counter() - started,
            error=f"{type(exc).__name__}: {str(exc)[:500]}",
        )
    finally:
        if image_path is not None:
            image_path.unlink(missing_ok=True)
        if process.pid is not None:
            process.close()
        event_queue.close()
        event_queue.join_thread()
        with JOBS_LOCK:
            JOB_PROCESSES.pop(job_id, None)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/generate")
def api_generate():
    prompt = request.form.get("prompt", "").strip()
    if not prompt:
        return jsonify(error="Enter a prompt before generating."), 400

    try:
        width = int(request.form.get("width", "544"))
        height = int(request.form.get("height", "256"))
        steps = int(request.form.get("steps", "3"))
        duration = float(request.form.get("duration", "10"))
        seed_input = int(request.form.get("seed", "-1"))
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError("Width and height must be positive multiples of 32.")
        if steps <= 0:
            raise ValueError("Steps must be a positive integer.")
        if seed_input < -1 or seed_input > 2**32 - 1:
            raise ValueError("Seed must be -1 or an integer from 0 to 4294967295.")
        frames = seconds_to_ltx_frames(duration, fps=24)
    except (TypeError, ValueError, OverflowError) as exc:
        return jsonify(error=str(exc)), 400

    image_file = request.files.get("source_image")
    image_path = None
    job_id = uuid.uuid4().hex[:12]
    if image_file and image_file.filename:
        safe_name = secure_filename(image_file.filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            return jsonify(error="Use a PNG, JPG, WEBP or BMP source image."), 400
        image_path = UPLOAD_DIR / f"{job_id}{suffix}"
        image_file.save(image_path)
        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception:
            image_path.unlink(missing_ok=True)
            return jsonify(error="The selected source image could not be opened."), 400

    actual_seed = random.randint(0, 2**32 - 1) if seed_input == -1 else seed_input
    params = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "duration": duration,
        "frames": frames,
        "fps": 24.0,
        "seed": actual_seed,
    }
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "cancel_requested": False,
            "stage": "queued",
            "progress": 0.0,
            "eta_seconds": None,
            "elapsed_seconds": 0.0,
            "actual_seed": actual_seed,
            "settings": {
                "width": width, "height": height, "steps": steps,
                "frames": frames, "fps": 24, "duration_seconds": frames / 24,
                "has_source_image": image_path is not None,
            },
        }

    worker = threading.Thread(
        target=_run_job, args=(job_id, params, image_path),
        name=f"sulphur-job-{job_id}", daemon=True,
    )
    worker.start()
    return jsonify(job_id=job_id, seed=actual_seed, frames=frames), 202


@app.post("/api/jobs/<job_id>/cancel")
def api_cancel_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify(error="job_not_found"), 404
        if job.get("status") not in {"queued", "running", "cancelling"}:
            return jsonify(status=job.get("status"), cancelled=False), 409
        job["cancel_requested"] = True
        job["status"] = "cancelling"
        job["stage"] = "cancelling"
        worker_entry = JOB_PROCESSES.get(job_id)
        if worker_entry is not None:
            worker_entry[1].set()
    return jsonify(status="cancelling", cancelled=True), 202


@app.get("/api/jobs/<job_id>")
def api_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify(error="job_not_found"), 404
        snapshot = dict(job)
    if snapshot.get("status") in {"queued", "running"} and snapshot.get("started_at"):
        snapshot["elapsed_seconds"] = time.perf_counter() - snapshot["started_at"]
    snapshot.pop("started_at", None)
    return jsonify(snapshot)


@app.get("/outputs/<path:filename>")
def output_file(filename):
    response = send_from_directory(OUTPUT_DIR, filename, as_attachment=request.args.get("download") == "1")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="Source image is too large (maximum 16 MB)."), 413


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
