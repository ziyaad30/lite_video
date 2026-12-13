"""Metadata-only inventory of GGUF timestep/AdaLN tensors.

PyCharm Run friendly. Reads GGUF tensor metadata and config only; does not
touch tensor payloads, allocate CUDA memory, or write files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import LTX_GGUF


KEYWORDS = (
    "adaln", "scale_shift", "av_ca", "prompt_adaln",
    "audio_adaln", "cross_scale", "cross_gate",
)


def main() -> int:
    try:
        if not LTX_GGUF.is_file():
            raise FileNotFoundError(str(LTX_GGUF))
        reader = GGUFReader(str(LTX_GGUF), "r")
        field = reader.fields.get("config")
        if field is None:
            raise RuntimeError("gguf_config_missing")
        raw = field.contents()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        root = json.loads(raw)
        config = root.get("transformer", {})
        rows = []
        for tensor in reader.tensors:
            name = str(tensor.name)
            if not any(word in name.lower() for word in KEYWORDS):
                continue
            rows.append({
                "name": name,
                "shape": list(reversed([int(x) for x in tensor.shape])),
                "type": str(tensor.tensor_type.name),
                "stored_bytes": int(tensor.n_bytes),
            })
        rows.sort(key=lambda item: item["name"])
        print(json.dumps({
            "status": "ok",
            "test": "gguf_adaln_map",
            "config": {
                key: config.get(key)
                for key in (
                    "timestep_scale_multiplier",
                    "av_ca_timestep_scale_multiplier",
                    "cross_attention_adaln",
                    "use_prompt_adaln_single",
                )
            },
            "resolved_use_prompt_adaln_single": config.get("use_prompt_adaln_single", True),
            "use_prompt_adaln_single_source": (
                "checkpoint" if "use_prompt_adaln_single" in config else "model_default_true"
            ),
            "matched_tensor_count": len(rows),
            "tensors": rows,
        }, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "gguf_adaln_map",
            "error_type": type(exc).__name__,
            "error": str(exc)[:200],
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
