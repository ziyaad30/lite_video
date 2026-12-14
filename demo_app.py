from __future__ import annotations

import base64
import binascii
import io
import logging
import math
import secrets
import threading
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image

from management.settings import (
    AUDIO_VAE,
    CONNECTOR_PROJECTION,
    GEMMA_GGUF,
    LTX_GGUF,
    LORA,
    VIDEO_VAE,
)
from pipelines import I2VPipeline, PipelineCancelledError, T2VPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("werkzeug").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs" / "generated"
UPLOADS = ROOT / "outputs" / "uploads"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024

_jobs: dict[str, dict] = {}
_lock = threading.RLock()
_PIPELINE_ASSETS = (
    LTX_GGUF,
    GEMMA_GGUF,
    CONNECTOR_PROJECTION,
    VIDEO_VAE,
    AUDIO_VAE,
)


def _set_job(job_id: str, **values) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is not None:
            job.update(values)


def _progress_callback(job_id: str, event: dict) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if not job or job["cancel_requested"]:
            return

        event_type = event.get("event")
        if event_type == "stage":
            stage = event.get("stage", "Generating")
            job["stage"] = {
                "conditioning": "Preparing prompt",
                "text_conditioning": "Preparing prompt",
                "image_encode": "Preparing reference image",
                "i2v_sampling": "Generating video",
                "sampling": "Generating video",
                "video_audio_decode": "Rendering video and audio",
                "decoding": "Rendering video and audio",
            }.get(stage, "Generating")
            try:
                job["progress"] = max(
                    job["progress"], min(0.95, float(event.get("progress", 0.0)))
                )
            except (TypeError, ValueError, OverflowError):
                pass
        elif event_type in ("progress", "block_progress"):
            try:
                total = max(1, int(event.get("total_pairs", 1)))
                completed = int(event.get("completed_pairs", 0))
                fraction = min(1.0, max(0.0, completed / total))
                job["stage"] = "Generating video"
                job["progress"] = max(job["progress"], 0.08 + 0.78 * fraction)
            except (TypeError, ValueError, OverflowError):
                pass


def _worker(job_id: str, payload: dict) -> None:
    output = OUTPUTS / f"{job_id}.mp4"
    image_path = Path(payload["image_path"]) if payload.get("image_path") else None
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    _set_job(
        job_id,
        status="generating",
        stage="Preparing generation",
        progress=0.01,
        started=time.time(),
    )

    def is_cancelled() -> bool:
        with _lock:
            job = _jobs.get(job_id)
            return job is None or bool(job["cancel_requested"])

    def report(event: dict) -> None:
        _progress_callback(job_id, event)

    try:
        pipeline_type = I2VPipeline if image_path else T2VPipeline
        app.logger.info(
            "Starting %s job=%s size=%sx%s frames=%s fps=%s steps=%s seed=%s LoRA=%s strength=%s",
            "I2V" if image_path else "T2V", job_id,
            payload["width"], payload["height"], payload["frames"], payload["fps"],
            payload["steps"], payload["seed"],
            "enabled" if payload.get("lora_enabled") else "disabled",
            payload.get("lora_strength", 1.0),
        )
        pipeline = pipeline_type()
        pipeline_options = {
            "width": payload["width"],
            "height": payload["height"],
            "num_frames": payload["frames"],
            "frame_rate": payload["fps"],
            "num_inference_steps": payload["steps"],
            "seed": payload["seed"],
            "output_path": output,
            "output_type": "path",
            "progress_callback": report,
            "cancel_callback": is_cancelled,
            "lora_path": LORA if payload.get("lora_enabled") else None,
            "lora_scale": payload.get("lora_strength", 1.0),
        }
        if image_path:
            result = pipeline(payload["prompt"], image_path, **pipeline_options)
        else:
            result = pipeline(payload["prompt"], **pipeline_options)

        if is_cancelled():
            output.unlink(missing_ok=True)
            _set_job(job_id, status="cancelled", stage="Cancelled")
            return
        if result.get("status") != "ok" or not output.is_file():
            raise RuntimeError(result.get("error", "Pipeline did not produce an MP4 output."))

        app.logger.info("Generation complete job=%s LoRA=%s", job_id, result.get("lora", {"enabled": False}))
        _set_job(
            job_id,
            status="complete",
            stage="Complete",
            progress=1.0,
            video_url=f"/media/{job_id}",
            width=payload["width"],
            height=payload["height"],
            duration=payload["frames"] / payload["fps"],
        )
    except PipelineCancelledError:
        output.unlink(missing_ok=True)
        _set_job(job_id, status="cancelled", stage="Cancelled")
    except Exception as exc:
        app.logger.exception("Generation failed for job %s", job_id)
        output.unlink(missing_ok=True)
        with _lock:
            job = _jobs.get(job_id)
            if job and job["status"] != "cancelled":
                job.update(
                    status="error",
                    stage="Generation failed",
                    error=str(exc)[:240],
                )
    finally:
        if image_path:
            try:
                image_path.unlink(missing_ok=True)
            except OSError:
                app.logger.warning(
                    "Could not remove temporary reference image: %s", image_path
                )
        _set_job(job_id, finished=time.time())


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    with _lock:
        active = any(
            job["status"] in ("queued", "generating", "cancelling")
            for job in _jobs.values()
        )
    return jsonify(
        {
            "ready": all(Path(path).is_file() for path in _PIPELINE_ASSETS),
            "busy": active,
            "backend": "reusable_pipelines",
        }
    )


@app.post("/api/run")
def run():
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify(error="Enter a prompt."), 400

    try:
        width = int(data.get("width", 512))
        height = int(data.get("height", 288))
        frames = int(data.get("frames", 73))
        fps = float(data.get("fps", 24))
        steps = int(data.get("steps", 2))
        seed = int(data.get("seed", -1))
    except (TypeError, ValueError, OverflowError):
        return jsonify(error="Invalid generation settings."), 400

    if min(width, height) <= 0 or fps <= 0 or steps <= 0 or seed < -1:
        return jsonify(error="Width, height, FPS and steps must be positive."), 400
    if frames < 9 or frames > 481 or (frames - 9) % 8:
        return jsonify(
            error="Frames must be 9 + 8k: 9, 17, 25, …, 481 (up to 20 seconds at 24 FPS)."
        ), 400
    if width % 32 or height % 32:
        return jsonify(error="Width and height must be multiples of 32."), 400

    lora_enabled = data.get("lora_enabled") is True
    try:
        lora_strength = float(data.get("lora_strength", 1.0))
    except (TypeError, ValueError, OverflowError):
        return jsonify(error="Invalid LoRA strength."), 400
    if not math.isfinite(lora_strength):
        return jsonify(error="LoRA strength must be finite."), 400
    if lora_enabled and not Path(LORA).is_file():
        return jsonify(error="Configured LoRA adapter is missing: " + str(LORA)), 503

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

    missing = [str(path) for path in _PIPELINE_ASSETS if not Path(path).is_file()]
    if missing:
        if image_path:
            image_path.unlink(missing_ok=True)
        return jsonify(error="Required model asset is missing: " + missing[0]), 503

    with _lock:
        if any(
            job["status"] in ("queued", "generating", "cancelling")
            for job in _jobs.values()
        ):
            if image_path:
                image_path.unlink(missing_ok=True)
            return jsonify(error="A generation is already running."), 409

        job_id = secrets.token_urlsafe(12)
        _jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "stage": "Queued",
            "progress": 0.0,
            "created": time.time(),
            "cancel_requested": False,
        }

    resolved_seed = secrets.randbelow(2**31) if seed == -1 else seed
    payload = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "frames": frames,
        "fps": fps,
        "steps": steps,
        "seed": resolved_seed,
        "lora_enabled": lora_enabled,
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
        hidden = {"created", "started", "finished", "cancel_requested"}
        return jsonify({key: value for key, value in job.items() if key not in hidden})


@app.post("/api/jobs/<job_id>/cancel")
def cancel(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            abort(404)
        if job["status"] in ("complete", "error", "cancelled"):
            return jsonify(error="This generation is no longer active."), 409
        job["cancel_requested"] = True
        job["status"] = "cancelling"
        job["stage"] = "Cancelling"
    return jsonify({"status": "cancelling"})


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
    return send_file(
        path,
        mimetype="video/mp4",
        as_attachment=True,
        download_name="lite-video.mp4",
        conditional=True,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7861, debug=False, threaded=True)
