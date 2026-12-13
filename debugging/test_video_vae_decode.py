#!/usr/bin/env python
"""Real-checkpoint Video VAE decode and CPU/GPU residency smoke test."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import VIDEO_VAE
from VAE.standalone_video_vae.runtime import StandaloneVideoVAE


def memory_snapshot():
    try:
        import psutil
        process = psutil.Process()
        return {
            "process_rss": int(process.memory_info().rss),
            "system_available": int(psutil.virtual_memory().available),
        }
    except Exception:
        return {"process_rss": None, "system_available": None}


def main() -> int:
    vae = None
    started = time.perf_counter()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        device = torch.device("cuda:0")

        # 73 frames at 24 FPS, 512x288:
        # video latent = [1,128,10,9,16], decoded frames = 10*8-7.
        latent = torch.randn((1, 128, 10, 9, 16), dtype=torch.float32, device="cpu")
        torch.cuda.synchronize(device)
        cuda_before = int(torch.cuda.memory_allocated(device))
        ram_before = memory_snapshot()

        vae = StandaloneVideoVAE(str(VIDEO_VAE), allow_tiled_fallback=True)
        weights_loaded_on_cpu = all(
            parameter.device.type == "cpu"
            for parameter in vae.model.parameters()
        )
        loaded_tensor_count = vae.loaded_tensor_count

        torch.cuda.reset_peak_memory_stats(device)
        frames = vae.decode(latent)
        torch.cuda.synchronize(device)

        output_shape = list(frames.shape)
        output_finite = bool(torch.isfinite(frames).all().item())
        expected_shape = [1, 73, 288, 512, 3]
        output_shape_valid = output_shape == expected_shape
        decoder_offloaded = all(
            parameter.device.type == "cpu"
            for parameter in vae.model.parameters()
        )
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        decode_seconds = round(time.perf_counter() - started, 3)
        ram_after_decode = memory_snapshot()

        vae.close()
        vae = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        allocated_after_close = int(torch.cuda.memory_allocated(device))
        reserved_after_close = int(torch.cuda.memory_reserved(device))
        result = {
            "status": "ok" if (
                weights_loaded_on_cpu and decoder_offloaded
                and output_shape_valid and output_finite
            ) else "error",
            "test": "video_vae_component_staged_decode",
            "checkpoint": Path(VIDEO_VAE).name,
            "latent_shape": list(latent.shape),
            "expected_output_shape": expected_shape,
            "output_shape": output_shape,
            "output_finite": output_finite,
            "weights_loaded_on_cpu": weights_loaded_on_cpu,
            "decoder_offloaded_after_decode": decoder_offloaded,
            "loaded_tensor_count": loaded_tensor_count,
            "compute_dtype": "torch.float32",
            "cuda": {
                "device": torch.cuda.get_device_name(device),
                "allocated_before": cuda_before,
                "peak_allocated": peak_allocated,
                "peak_reserved": peak_reserved,
                "allocated_after_close": allocated_after_close,
                "reserved_after_close": reserved_after_close,
            },
            "ram": {
                "before_load": ram_before,
                "after_decode": ram_after_decode,
            },
            "elapsed_seconds": decode_seconds,
        }
        print(json.dumps(result, separators=(",", ":")))
        return 0 if result["status"] == "ok" else 1
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "video_vae_component_staged_decode",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
        }, separators=(",", ":")))
        return 1
    finally:
        if vae is not None:
            vae.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
