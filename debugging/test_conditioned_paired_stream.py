#!/usr/bin/env python
"""Run all 48 real-conditioned LTX-2.3 paired transformer blocks."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test_gguf_sequential_paired_stream import DEFAULT_GGUF, run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--blocks", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47")
    parser.add_argument("--video-tokens", type=int, default=8)
    parser.add_argument("--audio-tokens", type=int, default=8)
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--latent-height", type=int, default=2)
    parser.add_argument("--latent-width", type=int, default=2)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--temporal-scale", type=int, default=8)
    parser.add_argument("--spatial-scale", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--safety-free-mib", type=int, default=512)
    parser.add_argument("--trim-block", type=int, default=7)
    parser.add_argument("--prompt", default="A small red fox walks through a snowy forest at sunrise.")
    parser.add_argument("--gemma", default=None)
    parser.add_argument("--projection", default=None)
    parser.add_argument("--gpu-layers", type=int, default=15)
    args = parser.parse_args()
    args.real_conditioning = True
    args.started = time.perf_counter()
    try:
        result = run(args)
        result["test"] = "gguf_conditioned_paired_stream"
        print(json.dumps(result, separators=(",", ":")))
        return 0 if result["status"] == "ok" else 1
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "gguf_conditioned_paired_stream",
            "error_type": type(exc).__name__,
            "error": str(exc)[:220],
            "elapsed_seconds": round(time.perf_counter() - args.started, 3),
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
