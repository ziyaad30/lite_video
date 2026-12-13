from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
DIAGNOSTIC = ROOT / "debugging" / "test_real_input_conditioned_paired_blocks.py"
app = Flask(__name__)

_lock = threading.RLock()
_task = None


def _public_task():
    with _lock:
        if _task is None:
            return {"running": False, "status": "idle"}
        visible = {key: value for key, value in _task.items() if key != "process"}
        visible["running"] = bool(_task.get("running"))
        return visible


def _worker(task_id: str, prompt: str, steps: int):
    global _task
    env = os.environ.copy()
    env["LITE_VIDEO_TEST_STEPS"] = str(steps)
    command = [
        sys.executable, "-u", str(DIAGNOSTIC),
        "--prompt", prompt,
    ]
    process = None
    try:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
            start_new_session=(os.name != "nt"),
        )
        with _lock:
            if _task and _task.get("id") == task_id:
                _task["process"] = process
                _task["status"] = "conditioning"
                _task["message"] = "Encoding prompt with Gemma in its isolated worker."
                _task["started_at"] = time.time()
                cancel_before_start = bool(_task.get("cancel_requested"))
            else:
                cancel_before_start = False
        if cancel_before_start:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               capture_output=True, check=False)
            else:
                import signal
                os.killpg(process.pid, signal.SIGTERM)

        def read_progress():
            for raw in process.stderr:
                line = raw.strip()
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if event.get("event") != "block_progress":
                    continue
                with _lock:
                    if _task and _task.get("id") == task_id:
                        _task.update({
                            "status": "sampling",
                            "message": "Streaming paired video/audio transformer blocks.",
                            "progress": event,
                        })

        stderr_thread = threading.Thread(target=read_progress, daemon=True)
        stderr_thread.start()
        return_code = process.wait()
        stdout = process.stdout.read() if process.stdout else ""
        stderr_thread.join(timeout=2)
        result = None
        for line in reversed(stdout.splitlines()):
            try:
                result = json.loads(line)
                break
            except ValueError:
                continue

        with _lock:
            if not _task or _task.get("id") != task_id:
                return
            if _task.get("cancel_requested"):
                _task.update({
                    "running": False, "status": "cancelled",
                    "message": "Run cancelled; the diagnostic process has exited.",
                })
            elif return_code == 0 and result and result.get("status") == "ok":
                _task.update({
                    "running": False, "status": "complete",
                    "message": "Sampling diagnostic passed. Final latents were verified; VAE decoding is not connected yet.",
                    "result": result,
                    "progress": {
                        **(_task.get("progress") or {}),
                        "completed_pairs": result.get("block_step_pairs_completed", 0),
                        "total_pairs": result.get("block_step_pairs_total", 0),
                    },
                })
            else:
                _task.update({
                    "running": False, "status": "error",
                    "message": "The diagnostic did not complete successfully.",
                    "result": result or {"status": "error", "return_code": return_code,
                                          "output": stdout[-1200:]},
                })
            _task["finished_at"] = time.time()
            _task["process"] = None
    except Exception as exc:
        with _lock:
            if _task and _task.get("id") == task_id:
                _task.update({
                    "running": False, "status": "error",
                    "message": "Unable to launch the diagnostic process.",
                    "result": {"error_type": type(exc).__name__, "error": str(exc)[:240]},
                    "process": None,
                })


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify(_public_task())


@app.post("/api/run")
def run():
    global _task
    payload = request.get_json(silent=True) or {}
    prompt = str(payload.get("prompt", "")).strip()
    try:
        steps = int(payload.get("steps", 2))
    except (TypeError, ValueError):
        return jsonify({"error": "Choose a sampler step count from 2 to 8."}), 400
    if not prompt:
        return jsonify({"error": "Enter a prompt before starting."}), 400
    if len(prompt) > 2000:
        return jsonify({"error": "Prompt must be 2,000 characters or fewer."}), 400
    if steps < 2 or steps > 8:
        return jsonify({"error": "Choose a sampler step count from 2 to 8."}), 400
    if not DIAGNOSTIC.is_file():
        return jsonify({"error": "Sampler diagnostic script is missing."}), 500

    with _lock:
        if _task and _task.get("running"):
            return jsonify({"error": "A generation run is already active."}), 409
        task_id = uuid.uuid4().hex
        _task = {
            "id": task_id, "running": True, "status": "starting",
            "message": "Preparing the isolated conditioning and transformer stages.",
            "prompt": prompt, "steps": steps, "progress": None,
            "result": None, "started_at": time.time(), "finished_at": None,
            "cancel_requested": False, "process": None,
        }
    threading.Thread(target=_worker, args=(task_id, prompt, steps), daemon=True).start()
    return jsonify({"ok": True, "task_id": task_id})


@app.post("/api/cancel")
def cancel():
    with _lock:
        if not _task or not _task.get("running"):
            return jsonify({"error": "There is no active run."}), 409
        _task["cancel_requested"] = True
        _task["message"] = "Stopping the diagnostic process and releasing its active stage."
        process = _task.get("process")
    if process is not None and process.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, check=False)
        else:
            import signal
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
