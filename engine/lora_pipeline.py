#!/usr/bin/env python
"""Optional LoRA launcher for the standalone T2V and I2V pipelines."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pipeline", choices=("t2v", "i2v"), required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--lora-strength", type=float, default=1.0)
    options, engine_args = parser.parse_known_args()

    from engine.runtime.lora_runtime import install_lora_runtime, restore_lora_runtime
    import math
    if not math.isfinite(options.lora_strength):
        raise ValueError("lora_strength_must_be_finite")
    if options.pipeline == "i2v":
        import engine.i2v_pipeline as generation
    else:
        import engine.t2v_pipeline as generation

    state = install_lora_runtime(options.lora, options.lora_strength)
    print(json.dumps({
        "event": "lora_enabled",
        "strength": state["strength"],
        "adapter_targets": len(state["adapter_stems"]),
    }, separators=(",", ":")), file=sys.stderr, flush=True)
    try:
        sys.argv = [sys.argv[0], *engine_args]
        return generation.main()
    finally:
        restore_lora_runtime(state)


if __name__ == "__main__":
    raise SystemExit(main())
