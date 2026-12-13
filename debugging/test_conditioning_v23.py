#!/usr/bin/env python
"""End-to-end real LTX-2.3 text conditioning; reports AV context without saving it."""
from __future__ import annotations
import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import GEMMA_GGUF, CONNECTOR_PROJECTION, LTX_GGUF


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma", default=str(GEMMA_GGUF))
    parser.add_argument("--projection", default=str(CONNECTOR_PROJECTION), help="LTX-2.3 aggregate projection safetensors")
    parser.add_argument("--gguf", default=str(LTX_GGUF), help="LTX-2.3 transformer GGUF")
    parser.add_argument("--gpu-layers", type=int, default=15)
    parser.add_argument("--prompt", default="A small red fox walks through a snowy forest at sunrise.")
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        import torch
        for label, path in (("gemma_gguf", args.gemma), ("connector_projection", args.projection), ("ltx_gguf", args.gguf)):
            if not Path(path).is_file():
                raise FileNotFoundError(f"{label}_not_found:{path}")
        from conditioning.conditioning_v23 import encode_prompt_v23
        result = encode_prompt_v23(args.prompt, args.gemma, args.projection, args.gguf, gpu_layers=args.gpu_layers)
        if not isinstance(result, list) or len(result) != 1 or len(result[0]) != 2:
            raise RuntimeError("conditioning_container_shape_invalid")
        context, metadata = result[0]
        if context.ndim != 3 or context.shape[0] != 1 or context.shape[-1] != 6144:
            raise RuntimeError(f"av_context_shape_invalid:{tuple(context.shape)}")
        if context.device.type != "cuda" or not bool(torch.isfinite(context).all().item()):
            raise RuntimeError("av_context_not_finite_cuda")
        mask = metadata.get("attention_mask")
        if mask is None or tuple(mask.shape) != tuple(context.shape[:2]) or mask.dtype != torch.bool:
            raise RuntimeError("attention_mask_shape_or_dtype_invalid")
        print(json.dumps({"status":"ok","test":"conditioning_v23_end_to_end","gemma_path":str(Path(args.gemma)),"projection_path":str(Path(args.projection)),"transformer_path":str(Path(args.gguf)),"real_gemma_capture":True,"real_projection":True,"real_connector_weights":True,"av_context_shape":list(context.shape),"dtype":str(context.dtype),"device":str(context.device),"attention_mask_shape":list(mask.shape),"finite":True,"elapsed_seconds":round(time.perf_counter()-started,3)},separators=(",",":")))
        del result, context, metadata, mask
        gc.collect()
        torch.cuda.empty_cache()
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","test":"conditioning_v23_end_to_end","error":type(exc).__name__,"detail":str(exc)[:500],"elapsed_seconds":round(time.perf_counter()-started,3)},separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
