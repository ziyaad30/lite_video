from __future__ import annotations

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify({
        "running": False,
        "status": "idle",
        "engine": "not_integrated",
        "message": "Production generation pipeline is not connected.",
    })


@app.post("/api/run")
def run():
    # Never route production requests through debugging scripts. The reusable
    # production pipeline must be implemented and integrated before enabling
    # generation here; returning a clear error is safer than faking a run.
    return jsonify({
        "error": "Production generation is not available yet. The diagnostic scripts are not an application backend."
    }), 503


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
