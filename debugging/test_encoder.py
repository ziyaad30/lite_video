#!/usr/bin/env python
"""Reproduce the app's spawned Gemma-conditioning worker without running the connector."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import (
    GEMMA_GGUF,
    GEMMA_N_BATCH,
    GEMMA_N_CTX,
    GEMMA_N_GPU_LAYERS,
)


def _encoder_worker(send_conn, prompt: str, model_path: str, gpu_layers: int) -> None:
    """Run the same prompt capture inside a fresh spawn child, as app.py does."""
    try:
        # Import inside the child: the app's parent process does not initialize
        # llama_cpp before spawning the conditioning worker.
        from conditioning.conditioning_v23 import (
            GEMMA_LAYERS,
            GEMMA_WIDTH,
            _capture_gemma_features,
        )
        features = _capture_gemma_features(prompt, model_path, gpu_layers)
        shape = list(features.shape)
        expected = [1, int(features.shape[1]), GEMMA_LAYERS * GEMMA_WIDTH]
        if shape != expected:
            raise RuntimeError(
                f"Prepared Gemma feature shape {shape}; expected {expected}"
            )
        import torch
        send_conn.send({
            "status": "ok",
            "prompt_tokens": int(features.shape[1]),
            "captured_layers": GEMMA_LAYERS,
            "hidden_size": GEMMA_WIDTH,
            "features_shape": shape,
            "finite": bool(torch.isfinite(features).all().item()),
        })
    except Exception as exc:
        send_conn.send({
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        })
    finally:
        send_conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, help="Use the exact prompt that failed in app.py.")
    args = parser.parse_args()

    started = time.perf_counter()
    result = {
        "test": "gemma_prompt_encoder_spawn_worker",
        "status": "error",
        "model": str(GEMMA_GGUF),
        "n_batch": GEMMA_N_BATCH,
        "n_ctx": GEMMA_N_CTX,
        "n_gpu_layers": GEMMA_N_GPU_LAYERS,
        "worker": "multiprocessing_spawn",
        "connector": False,
    }

    ctx = mp.get_context("spawn")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_encoder_worker,
        args=(send_conn, args.prompt, str(GEMMA_GGUF), GEMMA_N_GPU_LAYERS),
        name="gemma_encoder_test_worker",
    )
    try:
        process.start()
        send_conn.close()
        if recv_conn.poll(180):
            worker_result = recv_conn.recv()
            result.update(worker_result)
        else:
            result.update({
                "error_type": "TimeoutError",
                "error": "Gemma encoder worker produced no result within 180 seconds",
            })
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join()
            result["worker_terminated"] = True
        result["worker_exit_code"] = process.exitcode
        if result.get("status") == "ok" and process.exitcode != 0:
            result.update({
                "status": "error",
                "error_type": "WorkerExitError",
                "error": f"Worker exited with code {process.exitcode}",
            })
    except Exception as exc:
        result.update({
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        })
        if process.is_alive():
            process.terminate()
            process.join()
    finally:
        recv_conn.close()
        if not send_conn.closed:
            send_conn.close()

    result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    print(json.dumps(result, separators=(",", ":")))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
