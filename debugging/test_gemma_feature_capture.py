#!/usr/bin/env python
"""Run real Gemma-3 layer capture through the installed llama-cpp binding."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import GEMMA_GGUF


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma", default=str(GEMMA_GGUF), help="Path to the Gemma-3 12B GGUF")
    parser.add_argument("--gpu-layers", type=int, default=15)
    parser.add_argument("--prompt", default="A small red fox walks through a snowy forest at sunrise.")
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        import torch
        from conditioning.conditioning_v23 import _capture_gemma_features, GEMMA_LAYERS, GEMMA_WIDTH, FEATURE_WIDTH
        if not Path(args.gemma).is_file():
            raise FileNotFoundError(f"gemma_gguf_not_found:{args.gemma}")
        features = _capture_gemma_features(args.prompt, args.gemma, args.gpu_layers)
        if features.ndim != 3 or features.shape[0] != 1 or features.shape[2] != FEATURE_WIDTH:
            raise RuntimeError(f"feature_shape_mismatch:{tuple(features.shape)}")
        if features.dtype != torch.bfloat16 or not bool(torch.isfinite(features).all().item()):
            raise RuntimeError(f"invalid_feature_dtype_or_values:{features.dtype}")
        print(json.dumps({"status":"ok","test":"gemma_feature_capture","model":"Gemma-3-12B","model_path":str(Path(args.gemma)),"layers":GEMMA_LAYERS,"hidden_width":GEMMA_WIDTH,"tokens":int(features.shape[1]),"feature_shape":list(features.shape),"dtype":str(features.dtype),"finite":True,"gpu_layers":args.gpu_layers,"elapsed_seconds":round(time.perf_counter()-started,3)},separators=(",",":")))
        del features
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","test":"gemma_feature_capture","error":type(exc).__name__,"detail":str(exc)[:500],"elapsed_seconds":round(time.perf_counter()-started,3)},separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
