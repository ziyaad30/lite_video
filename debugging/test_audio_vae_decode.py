#!/usr/bin/env python
"""Real-checkpoint Audio VAE decode and component-residency smoke test."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import AUDIO_VAE
from VAE.standalone_audio_vae.runtime import StandaloneAudioVAE


def main() -> int:
    vae = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        device = torch.device("cuda:0")
        # 73 frames at 24 FPS => 3.0417 s => 76 audio latent tokens
        # at 25 latent tokens/s. This exercises the real T2V decode geometry.
        latent = torch.randn((1, 8, 76, 16), dtype=torch.float32, device="cpu")
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)

        vae = StandaloneAudioVAE(str(AUDIO_VAE), device=str(device))
        loaded_on_cpu = all(
            parameter.device.type == "cpu"
            for parameter in vae.model.parameters()
        )
        waveform = vae.decode(latent)
        torch.cuda.synchronize(device)

        finite = bool(torch.isfinite(waveform).all().item())
        output_shape = list(waveform.shape)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        after_allocated = int(torch.cuda.memory_allocated(device))
        after_reserved = int(torch.cuda.memory_reserved(device))
        components_offloaded = vae._active_component is None and all(
            parameter.device.type == "cpu"
            for parameter in vae.model.parameters()
        )
        result = {
            "status": "ok" if finite and loaded_on_cpu and components_offloaded else "error",
            "test": "audio_vae_component_staged_decode",
            "checkpoint": Path(AUDIO_VAE).name,
            "latent_shape": list(latent.shape),
            "expected_mel_frames": 301,
            "output_shape": output_shape,
            "output_sample_rate": vae.output_sample_rate,
            "output_finite": finite,
            "weights_loaded_on_cpu": loaded_on_cpu,
            "components_offloaded_after_decode": components_offloaded,
            "loaded_tensor_count": vae.loaded_tensor_count,
            "cuda": {
                "device": torch.cuda.get_device_name(device),
                "allocated_before": before,
                "peak_allocated": peak_allocated,
                "peak_reserved": peak_reserved,
                "allocated_after": after_allocated,
                "reserved_after": after_reserved,
            },
        }
        print(json.dumps(result, separators=(",", ":")))
        return 0 if result["status"] == "ok" else 1
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "audio_vae_component_staged_decode",
            "error": type(exc).__name__,
            "detail": str(exc)[:400],
        }, separators=(",", ":")))
        return 1
    finally:
        if vae is not None:
            vae.close()


if __name__ == "__main__":
    raise SystemExit(main())
