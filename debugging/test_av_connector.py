#!/usr/bin/env python
"""Load and execute one real LTX-2.3 AV connector using GGUF weights."""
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

from management.settings import LTX_GGUF


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", default=str(LTX_GGUF), help="Path to the LTX-2.3 transformer GGUF")
    parser.add_argument("--modality", choices=("video", "audio"), required=True)
    parser.add_argument("--tokens", type=int, default=1024)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        import torch
        from gguf import GGUFReader
        from conditioning import conditioning_v23, embeddings_connector
        if not Path(args.gguf).is_file():
            raise FileNotFoundError(f"ltx_gguf_not_found:{args.gguf}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is intentionally disabled")
        if args.tokens <= 0:
            raise ValueError("tokens_must_be_positive")
        cfg = conditioning_v23.MODALITIES[args.modality]
        reader = GGUFReader(str(Path(args.gguf).expanduser()), mode="r")
        connector = conditioning_v23._load_connector(reader, embeddings_connector, cfg, include_registers=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        device = torch.device("cuda")
        sample = torch.randn((1, args.tokens, cfg["width"]), device=device, dtype=torch.float32)
        with torch.inference_mode():
            output, mask = connector(sample, None, execution_device=device)
        torch.cuda.synchronize()
        expected_tokens = ((max(1024, args.tokens) + 127) // 128) * 128
        if mask is not None or tuple(output.shape) != (1, expected_tokens, cfg["width"]):
            raise RuntimeError(f"connector_output_shape_or_mask_invalid:{tuple(output.shape)}")
        if output.device.type != "cuda" or not bool(torch.isfinite(output).all().item()):
            raise RuntimeError("connector_output_not_finite_cuda")
        result = {"status":"ok","test":"av_connector","modality":args.modality,"model_path":str(Path(args.gguf)),"real_gguf_weights":True,"blocks":8,"registers":128,"input_shape":list(sample.shape),"output_shape":list(output.shape),"dtype":str(output.dtype),"device":str(output.device),"peak_allocated_bytes":int(torch.cuda.max_memory_allocated()),"peak_reserved_bytes":int(torch.cuda.max_memory_reserved()),"finite":True,"elapsed_seconds":round(time.perf_counter()-started,3)}
        print(json.dumps(result,separators=(",",":")))
        del output, sample, connector, reader
        gc.collect()
        torch.cuda.empty_cache()
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","test":"av_connector","modality":args.modality,"error":type(exc).__name__,"detail":str(exc)[:500],"elapsed_seconds":round(time.perf_counter()-started,3)},separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
