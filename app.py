from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs" / "generated"
ENGINE = ROOT / "engine" / "generate.py"
app = Flask(__name__)
_jobs: dict[str, dict] = {}
_lock = threading.RLock()


def _worker(job_id: str, payload: dict) -> None:
    output = OUTPUTS / f"{job_id}.mp4"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ENGINE),
        "--prompt", payload["prompt"],
        "--width", str(payload["width"]),
        "--height", str(payload["height"]),
        "--frames", str(payload.get("frames", 73)),
        "--fps", str(payload.get("fps", 24)),
        "--steps", str(payload.get("steps", 2)),
        "--seed", str(payload.get("seed", secrets.randbelow(2**31))),
        "--output", str(output),
    ]
    with _lock:
        _jobs[job_id].update(status="generating", stage="Starting", progress=0.01, started=time.time())
    try:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        with _lock:
            _jobs[job_id]["process"] = process
        stderr_lines = []
        assert process.stderr is not None
        print(f"[lite-video] Engine started (job {job_id}).", file=sys.stderr, flush=True)
        for line in process.stderr:
            raw_line = line.rstrip("\\r\\n")
            if raw_line:
                stderr_lines.append(raw_line)
                print(f"[engine] {raw_line}", file=sys.stderr, flush=True)
            try:
                event = json.loads(raw_line)
            except (ValueError, TypeError):
                continue
            with _lock:
                job = _jobs.get(job_id)
                if not job or job["status"] == "cancelled":
                    process.kill()
                    return
                if event.get("event") == "stage":
                    stage = event.get("stage", "Generating")
                    job["stage"] = {
                        "conditioning": "Preparing prompt",
                        "sampling": "Generating video",
                        "decoding": "Rendering video and audio",
                    }.get(stage, "Generating")
                    job["progress"] = max(job["progress"], float(event.get("progress", 0)))
                elif event.get("event") in ("progress", "block_progress"):
                    total = max(1, int(event.get("total_pairs", 1)))
                    done = int(event.get("completed_pairs", 0))
                    job["stage"] = "Generating video"
                    job["progress"] = max(job["progress"], min(0.86, 0.08 + 0.78 * done / total))
        stdout = process.stdout.read() if process.stdout else ""
        code = process.wait()
        result = json.loads(stdout.strip().splitlines()[-1]) if stdout.strip() else {}
        if stdout.strip():
            print(f"[engine:stdout] {stdout.strip().splitlines()[-1]}", file=sys.stderr, flush=True)
        if code != 0 or result.get("status") != "ok" or not output.is_file():
            detail = result.get("error") or result.get("error_type") or "Generation failed."
            if stderr_lines:
                detail = f"{detail} | {stderr_lines[-1]}"
            raise RuntimeError(detail)
        print(f"[lite-video] Generation complete (job {job_id}).", file=sys.stderr, flush=True)
        with _lock:
            _jobs[job_id].update(
                status="complete", stage="Complete", progress=1.0,
                video_url=f"/media/{job_id}", width=payload["width"],
                height=payload["height"], duration=payload.get("frames", 73) / payload.get("fps", 24),
            )
    except Exception as exc:
        app.logger.exception("Generation failed for job %s", job_id)
        with _lock:
            job = _jobs.get(job_id)
            if job and job["status"] != "cancelled":
                job.update(status="error", stage="Generation failed", error=str(exc)[:240])
    finally:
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
    except (TypeError, ValueError, OverflowError):
        return jsonify(error="Invalid generation settings."), 400
    if min(width, height, frames) <= 0 or fps <= 0 or steps <= 0:
        return jsonify(error="Width, height, frames, FPS and steps must be positive."), 400
    if width % 32 or height % 32:
        return jsonify(error="Width and height must be multiples of 32."), 400
    if not ENGINE.is_file():
        return jsonify(error="The production generation engine is missing."), 503
    with _lock:
        if any(j["status"] in ("queued", "generating") for j in _jobs.values()):
            return jsonify(error="A generation is already running."), 409
        job_id = secrets.token_urlsafe(12)
        _jobs[job_id] = {"id": job_id, "status": "queued", "stage": "Queued", "progress": 0.0, "created": time.time()}
    payload = {"prompt": prompt, "width": width, "height": height, "frames": frames, "fps": fps, "steps": steps}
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
