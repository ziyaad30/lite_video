from __future__ import annotations

import base64
import binascii
import io
import logging
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image

from management.settings import LORA

logging.getLogger("werkzeug").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs" / "generated"
ENGINE = ROOT / "engine" / "t2v_pipeline.py"
I2V_ENGINE = ROOT / "engine" / "i2v_pipeline.py"
LORA_ENGINE = ROOT / "engine" / "lora_pipeline.py"
UPLOADS = ROOT / "outputs" / "uploads"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024
_jobs: dict[str, dict] = {}
_lock = threading.RLock()


def _worker(job_id: str, payload: dict) -> None:
    output = OUTPUTS / f"{job_id}.mp4"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    image_path = Path(payload["image_path"]) if payload.get("image_path") else None
    engine = (LORA_ENGINE if payload.get("lora_enabled") else
              (I2V_ENGINE if image_path else ENGINE))
    command = [
        sys.executable, str(engine),
        "--prompt", payload["prompt"],
        "--width", str(payload["width"]),
        "--height", str(payload["height"]),
        "--frames", str(payload.get("frames", 73)),
        "--fps", str(payload.get("fps", 24)),
        "--steps", str(payload.get("steps", 2)),
        "--seed", str(payload.get("seed", secrets.randbelow(2**31))),
        "--output", str(output),
    ]
    if payload.get("lora_enabled"):
        command.extend([
            "--pipeline", "i2v" if image_path else "t2v",
            "--lora", str(LORA),
            "--lora-strength", str(payload["lora_strength"]),
        ])
    if image_path:
        command.insert(2, str(image_path))
    with _lock:
        _jobs[job_id].update(status="generating", stage="Starting", progress=0.01, started=time.time())
    try:
        # Merge both child streams so stdout cannot fill its pipe while the
        # parent is waiting on stderr. -u makes Python diagnostics immediate.
        command.insert(1, "-u")
        print(f"[lite-video] Engine started (job {job_id}).", file=sys.stderr, flush=True)
        print(f"[lite-video] Command: {subprocess.list2cmdline(command)}", file=sys.stderr, flush=True)
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        with _lock:
            _jobs[job_id]["process"] = process
        result = {}
        assert process.stdout is not None
        for line in process.stdout:
            raw_line = line.rstrip("\r\n")
            if not raw_line:
                continue
            # Every engine line (including Python tracebacks) is visible in
            # the terminal that launched app.py.
            print(f"[engine] {raw_line}", file=sys.stderr, flush=True)
            try:
                event = json.loads(raw_line)
            except (json.JSONDecodeError, TypeError):
                # Engine diagnostics and traceback lines are plain text, not events.
                continue
            if not isinstance(event, dict):
                continue
            if event.get("status") in ("ok", "error"):
                result = event
            try:
                if event.get("event") == "stage":
                    progress = float(event.get("progress", 0))
                    stage = event.get("stage", "Generating")
                    with _lock:
                        job = _jobs.get(job_id)
                        if not job or job["status"] == "cancelled":
                            process.kill()
                            return
                        job["stage"] = {
                            "conditioning": "Preparing prompt",
                            "text_conditioning": "Preparing prompt",
                            "image_encode": "Preparing reference image",
                            "i2v_sampling": "Generating video",
                            "sampling": "Generating video",
                            "video_audio_decode": "Rendering video and audio",
                            "decoding": "Rendering video and audio",
                        }.get(stage, "Generating")
                        job["progress"] = max(job["progress"], progress)
                elif event.get("event") in ("progress", "block_progress"):
                    total = max(1, int(event.get("total_pairs", 1)))
                    done = int(event.get("completed_pairs", 0))
                    with _lock:
                        job = _jobs.get(job_id)
                        if not job or job["status"] == "cancelled":
                            process.kill()
                            return
                        job["stage"] = "Generating video"
                        job["progress"] = max(job["progress"], min(0.86, 0.08 + 0.78 * done / total))
            except (TypeError, ValueError, OverflowError) as event_error:
                print(f"[lite-video] Ignoring malformed engine event: {event_error}; line={raw_line[:240]!r}", file=sys.stderr, flush=True)
                continue
        code = process.wait()
        if code != 0 or result.get("status") != "ok" or not output.is_file():
            detail = result.get("error") or result.get("error_type") or f"Engine exited with code {code}."
            raise RuntimeError(detail)

        print(f"[lite-video] Generation complete (job {job_id}).", file=sys.stderr, flush=True)
        with _lock:
            _jobs[job_id].update(
                status="complete", stage="Complete", progress=1.0,
                video_url=f"/media/{job_id}", width=payload["width"],
                height=payload["height"], duration=payload.get("frames", 73) / payload.get("fps", 24),
                seed=payload["seed"],
            )
    except Exception as exc:
        app.logger.exception("Generation failed for job %s", job_id)
        with _lock:
            job = _jobs.get(job_id)
            if job and job["status"] != "cancelled":
                job.update(status="error", stage="Generation failed", error=str(exc)[:240])
    finally:
        if image_path:
            try:
                image_path.unlink(missing_ok=True)
            except OSError:
                app.logger.warning("Could not remove temporary reference image: %s", image_path)
        with _lock:
            job = _jobs.get(job_id)
            if job:
                job.pop("process", None)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    with _lock:
        active = any(j["status"] in ("queued", "generating") for j in _jobs.values())
    return jsonify({"ready": ENGINE.is_file(), "busy": active})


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
    try:
        lora_strength = float(data.get("lora_strength", 1.0))
    except (TypeError, ValueError, OverflowError):
        return jsonify(error="Invalid LoRA strength."), 400
    if lora_enabled and (not math.isfinite(lora_strength)):
        return jsonify(error="LoRA strength must be a finite number."), 400
    if lora_enabled and not LORA.is_file():
        return jsonify(error="Configured LoRA file is missing: " + str(LORA)), 503
    image_path = None
    encoded_image = data.get("image_base64")
    if encoded_image:
        if not I2V_ENGINE.is_file():
            return jsonify(error="The I2V generation pipeline is missing."), 503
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
    if not ENGINE.is_file():
        if image_path:
            image_path.unlink(missing_ok=True)
        return jsonify(error="The production generation engine is missing."), 503
    with _lock:
        if any(j["status"] in ("queued", "generating") for j in _jobs.values()):
            if image_path:
                image_path.unlink(missing_ok=True)
            return jsonify(error="A generation is already running."), 409
        job_id = secrets.token_urlsafe(12)
        _jobs[job_id] = {"id": job_id, "status": "queued", "stage": "Queued", "progress": 0.0, "created": time.time()}
    resolved_seed = secrets.randbelow(2**31) if seed == -1 else seed
    payload = {"prompt": prompt, "width": width, "height": height, "frames": frames, "fps": fps, "steps": steps, "seed": resolved_seed, "lora_enabled": lora_enabled, "lora_strength": lora_strength}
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
        return jsonify({k: v for k, v in job.items() if k not in ("process", "created", "started")})


@app.post("/api/jobs/<job_id>/cancel")
def cancel(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            abort(404)
        process = job.get("process")
        if process and process.poll() is None:
            process.terminate()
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
    return send_file(path, mimetype="video/mp4", as_attachment=True, download_name="lite-video.mp4", conditional=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
