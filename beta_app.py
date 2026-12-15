from __future__ import annotations

# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.

import base64
import binascii
import ctypes
import gc
import io
import logging
import math
import os
import secrets
import threading
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image

from management.settings import LORA

logging.getLogger("werkzeug").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent
LORA_DIR = ROOT / "models" / "loras"
OUTPUTS = ROOT / "outputs" / "generated"
UPLOADS = ROOT / "outputs" / "uploads"
T2V_API = ROOT / "pipelines" / "t2v_pipeline.py"
I2V_API = ROOT / "pipelines" / "i2v_pipeline.py"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024
_jobs: dict[str, dict] = {}
_lock = threading.RLock()


def _cancelled(job_id: str) -> bool:
    with _lock:
        job = _jobs.get(job_id)
        return not job or job.get("status") == "cancelled"


def _progress(job_id: str, event: dict) -> None:
    event_type = event.get("event")
    log_line = None
    with _lock:
        job = _jobs.get(job_id)
        if not job or job["status"] == "cancelled":
            return
        elapsed = max(0.0, time.time() - job.get("started", time.time()))
        if event_type == "stage":
            stage = str(event.get("stage", "Generating"))
            display_stage = {
                "conditioning": "Preparing prompt",
                "text_conditioning": "Preparing prompt",
                "image_encode": "Preparing reference image",
                "sampling": "Generating video",
                "i2v_sampling": "Generating video",
                "video_audio_decode": "Rendering video and audio",
                "decoding": "Rendering video and audio",
            }.get(stage, stage.replace("_", " ").title())
            job["stage"] = display_stage
            try:
                stage_progress = float(event.get("progress", 0.0))
                job["progress"] = max(job["progress"], stage_progress)
            except (TypeError, ValueError, OverflowError):
                stage_progress = 0.0
            log_line = f"[beta] {display_stage} ({elapsed:.1f}s elapsed)"
        elif event_type in ("progress", "block_progress"):
            try:
                total = max(1, int(event.get("total_pairs", 1)))
                done = max(0, int(event.get("completed_pairs", 0)))
                percent = min(100.0, 100.0 * done / total)
                job["stage"] = "Generating video"
                job["progress"] = max(job["progress"], min(1.0, done / total))
                if event_type == "block_progress":
                    step = event.get("step", "?")
                    steps = event.get("steps", "?")
                    block = event.get("last_block", "?")
                    completed_blocks = event.get("completed_blocks", "?")
                    total_blocks = event.get("total_blocks", "?")
                    log_line = (
                        f"[beta] Sampling {percent:5.1f}% | step {step}/{steps} "
                        f"| block {block} ({completed_blocks}/{total_blocks}) "
                        f"| {done}/{total} block-step pairs | {elapsed:.1f}s"
                    )
                else:
                    log_line = f"[beta] Sampling {percent:.1f}% | {done}/{total} pairs | {elapsed:.1f}s"
            except (TypeError, ValueError, OverflowError):
                pass
    if log_line:
        app.logger.info("%s", log_line)


def _trim_worker_memory() -> None:
    """Return freed Python allocations to Windows after a generation thread."""
    gc.collect()
    if os.name != "nt":
        return
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL
    if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())


def _worker(job_id: str, payload: dict) -> None:
    output = OUTPUTS / f"{job_id}.mp4"
    image_path = Path(payload["image_path"]) if payload.get("image_path") else None
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    pipeline = result = None

    with _lock:
        job = _jobs.get(job_id)
        if not job or job["status"] == "cancelled":
            return
        job.update(status="generating", stage="Starting", progress=0.00, started=time.time())

    try:
        # Import the reusable APIs here so Flask can start without initializing
        # the transformer/CUDA runtime. Both APIs receive LoRA explicitly.
        if image_path is not None:
            from pipelines import I2VPipeline, I2VPipelineConfig

            pipeline = I2VPipeline(I2VPipelineConfig(
                lora_path=payload["lora_paths"] if payload["lora_enabled"] else None,
                lora_scale=payload["lora_strength"],
            ))
            result = pipeline(
                payload["prompt"], image_path,
                width=payload["width"], height=payload["height"],
                num_frames=payload["frames"], frame_rate=payload["fps"],
                num_inference_steps=payload["steps"], seed=payload["seed"],
                output_path=output, output_type="path",
                progress_callback=lambda event: _progress(job_id, event),
                cancel_callback=lambda: _cancelled(job_id),
            )
        else:
            from pipelines import T2VPipeline, T2VPipelineConfig

            pipeline = T2VPipeline(T2VPipelineConfig(
                lora_path=LORA if payload["lora_enabled"] else None,
                lora_scale=payload["lora_strength"],
            ))
            result = pipeline(
                payload["prompt"],
                width=payload["width"], height=payload["height"],
                num_frames=payload["frames"], frame_rate=payload["fps"],
                num_inference_steps=payload["steps"], seed=payload["seed"],
                output_path=output, output_type="path",
                progress_callback=lambda event: _progress(job_id, event),
                cancel_callback=lambda: _cancelled(job_id),
            )

        if _cancelled(job_id):
            return
        if result.get("status") != "ok" or not output.is_file():
            raise RuntimeError(result.get("error", "Pipeline did not produce a playable MP4."))

        with _lock:
            job = _jobs.get(job_id)
            if job and job["status"] != "cancelled":
                job.update(
                    status="complete", stage="Complete", progress=1.0,
                    video_url=f"/media/{job_id}", width=payload["width"],
                    height=payload["height"],
                    duration=payload["frames"] / payload["fps"],
                )
    except Exception as exc:
        from pipelines import PipelineCancelledError
        if isinstance(exc, PipelineCancelledError) or _cancelled(job_id):
            with _lock:
                job = _jobs.get(job_id)
                if job:
                    job.update(status="cancelled", stage="Cancelled")
            return
        app.logger.exception("Generation failed for job %s", job_id)
        with _lock:
            job = _jobs.get(job_id)
            if job and job["status"] != "cancelled":
                job.update(status="error", stage="Generation failed", error=str(exc)[:240])
    finally:
        # Path-mode pipelines return only media metadata to the UI. Drop all
        # worker references explicitly before trimming the process working set.
        result = None
        pipeline = None
        try:
            _trim_worker_memory()
        except Exception:
            app.logger.exception("Post-generation memory cleanup failed for job %s", job_id)
        if image_path:
            try:
                image_path.unlink(missing_ok=True)
            except OSError:
                app.logger.warning("Could not remove temporary reference image: %s", image_path)


@app.get("/")
def index():
    return render_template("index.html")


def _available_loras() -> dict[str, Path]:
    """Return safe, stable identifiers for local adapter files."""
    candidates = list(LORA_DIR.glob("*.safetensors")) if LORA_DIR.is_dir() else []
    if LORA is not None and LORA.is_file() and LORA not in candidates:
        candidates.append(LORA)
    available: dict[str, Path] = {}
    for path in candidates:
        resolved = path.resolve()
        try:
            adapter_id = resolved.relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            adapter_id = "configured/" + resolved.name
        if adapter_id not in available:
            available[adapter_id] = resolved
    return available


@app.get("/api/loras")
def lora_options():
    available = _available_loras()
    return jsonify(adapters=[
        {"id": adapter_id, "name": path.name}
        for adapter_id, path in sorted(available.items(), key=lambda item: item[1].name.casefold())
    ])


@app.get("/api/status")
def status():
    with _lock:
        active = any(j["status"] in ("queued", "generating") for j in _jobs.values())
    return jsonify({
        "ready": T2V_API.is_file() and I2V_API.is_file(),
        "busy": active,
    })


@app.post("/api/run")
def run():
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify(error="Enter a prompt."), 400
    try:
        width, height = int(data.get("width", 512)), int(data.get("height", 288))
        frames, fps = int(data.get("frames", 73)), float(data.get("fps", 24))
        steps = int(data.get("steps", 2))
        seed = int(data.get("seed", -1))
    except (TypeError, ValueError, OverflowError):
        return jsonify(error="Invalid generation settings."), 400
    if min(width, height) <= 0 or fps <= 0 or steps <= 0 or seed < -1:
        return jsonify(error="Width, height, FPS and steps must be positive."), 400
    if frames < 9 or frames > 481 or (frames - 9) % 8:
        return jsonify(error="Frames must be 9 + 8k: 9, 17, 25, …, 481 (up to 20 seconds at 24 FPS)."), 400
    if width % 32 or height % 32:
        return jsonify(error="Width and height must be multiples of 32."), 400

    lora_enabled = data.get("lora_enabled") is True
    raw_lora_paths = data.get("lora_paths", [])
    if not isinstance(raw_lora_paths, list) or any(not isinstance(item, str) for item in raw_lora_paths):
        return jsonify(error="LoRA selections must be a list of adapter IDs."), 400
    if len(raw_lora_paths) != len(set(raw_lora_paths)):
        return jsonify(error="Duplicate LoRA selections are not allowed."), 400
    available_loras = _available_loras()
    if lora_enabled and not raw_lora_paths and LORA is not None and LORA.is_file():
        try:
            fallback_id = LORA.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            fallback_id = "configured/" + LORA.resolve().name
        raw_lora_paths = [fallback_id]
    unknown_loras = [item for item in raw_lora_paths if item not in available_loras]
    if lora_enabled and (not raw_lora_paths or unknown_loras):
        return jsonify(error="Select one or more available LoRA adapters."), 400
    selected_lora_paths = [str(available_loras[item]) for item in raw_lora_paths]
    try:
        lora_strength = float(data.get("lora_strength", 1.0))
    except (TypeError, ValueError, OverflowError):
        return jsonify(error="Invalid LoRA strength."), 400
    if not math.isfinite(lora_strength):
        return jsonify(error="LoRA strength must be a finite number."), 400
    if not T2V_API.is_file() or not I2V_API.is_file():
        return jsonify(error="The reusable generation pipeline is missing."), 503

    image_path = None
    encoded_image = data.get("image_base64")
    if encoded_image:
        try:
            raw_image = base64.b64decode(encoded_image, validate=True)
            if not raw_image or len(raw_image) > 16 * 1024 * 1024:
                return jsonify(error="Reference image must be 16 MB or smaller."), 400
            with Image.open(io.BytesIO(raw_image)) as check:
                check.verify()
                image_format = check.format
            extensions = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
            if image_format not in extensions:
                return jsonify(error="Upload a PNG, JPEG or WebP reference image."), 400
            UPLOADS.mkdir(parents=True, exist_ok=True)
            image_path = UPLOADS / f"{secrets.token_urlsafe(16)}{extensions[image_format]}"
            image_path.write_bytes(raw_image)
        except (binascii.Error, ValueError, OSError) as exc:
            return jsonify(error=f"Invalid reference image: {str(exc)[:120]}"), 400

    with _lock:
        if any(j["status"] in ("queued", "generating") for j in _jobs.values()):
            if image_path:
                image_path.unlink(missing_ok=True)
            return jsonify(error="A generation is already running."), 409
        job_id = secrets.token_urlsafe(12)
        _jobs[job_id] = {
            "id": job_id, "status": "queued", "stage": "Queued",
            "progress": 0.0, "created": time.time(),
        }

    resolved_seed = secrets.randbelow(2**31) if seed == -1 else seed
    payload = {
        "prompt": prompt, "width": width, "height": height,
        "frames": frames, "fps": fps, "steps": steps, "seed": resolved_seed,
        "lora_enabled": lora_enabled, "lora_paths": selected_lora_paths,
        "lora_strength": lora_strength,
    }
    if image_path:
        payload["image_path"] = str(image_path)
    threading.Thread(target=_worker, args=(job_id, payload), daemon=True).start()
    return jsonify({"job_id": job_id, "status": "queued"}), 202


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            abort(404)
        return jsonify({k: v for k, v in job.items() if k not in ("created", "started")})


@app.post("/api/jobs/<job_id>/cancel")
def cancel(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            abort(404)
        if job["status"] in ("queued", "generating"):
            job.update(status="cancelled", stage="Cancelled")
    return jsonify({"status": "cancelled"})


@app.get("/media/<job_id>")
def media(job_id: str):
    path = OUTPUTS / f"{job_id}.mp4"
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="video/mp4", as_attachment=False, conditional=True)


@app.get("/media/<job_id>/download")
def download(job_id: str):
    path = OUTPUTS / f"{job_id}.mp4"
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="video/mp4", as_attachment=True,
                     download_name="lite-video.mp4", conditional=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7861, debug=False, threaded=True)
