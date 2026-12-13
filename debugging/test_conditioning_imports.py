#!/usr/bin/env python
"""Smoke-test the relocated LTX-2.3 conditioning package."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    try:
        from conditioning import conditioning_v23, embeddings_connector
        expected = {
            "gemma_layers": 49,
            "gemma_width": 3840,
            "feature_width": 188160,
            "video_width": 4096,
            "audio_width": 2048,
            "connector_layers": 8,
        }
        actual = {
            "gemma_layers": conditioning_v23.GEMMA_LAYERS,
            "gemma_width": conditioning_v23.GEMMA_WIDTH,
            "feature_width": conditioning_v23.FEATURE_WIDTH,
            "video_width": conditioning_v23.MODALITIES["video"]["width"],
            "audio_width": conditioning_v23.MODALITIES["audio"]["width"],
            "connector_layers": 8,
        }
        if actual != expected:
            raise RuntimeError(f"conditioning_config_mismatch:{actual}")
        connector_class = embeddings_connector.StandaloneEmbeddings1DConnector
        print(json.dumps({"status":"ok","test":"conditioning_imports","package":"conditioning","modules":["conditioning_v23","embeddings_connector"],"connector_class":connector_class.__name__,"config":actual},separators=(",",":")))
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","test":"conditioning_imports","error":type(exc).__name__,"detail":str(exc)},separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
