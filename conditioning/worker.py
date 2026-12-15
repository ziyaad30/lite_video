"""Standalone subprocess entry point for ComfyUI Gemma conditioning."""
from __future__ import annotations
import io, json, sys
from pathlib import Path

def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        import torch
        from conditioning.conditioning_v23 import encode_prompt_v23
        result = encode_prompt_v23(
            prompt=request["prompt"], gemma_path=request["gemma_path"],
            projection_path=request["projection_path"], gguf_path=request["gguf_path"],
            gpu_layers=int(request["gpu_layers"]),
        )
        cpu_result = []
        for tensor, metadata in result:
            cpu_result.append([
                tensor.detach().to(device="cpu").contiguous(),
                {key: (value.detach().to(device="cpu").contiguous()
                       if isinstance(value, torch.Tensor) else value)
                 for key, value in metadata.items()},
            ])
        buffer = io.BytesIO()
        torch.save(cpu_result, buffer)
        sys.stdout.buffer.write(b"OK\\0" + buffer.getvalue())
        sys.stdout.buffer.flush()
        return 0
    except BaseException as exc:
        payload = json.dumps({"error": type(exc).__name__, "message": str(exc)[:500]},
                             separators=(",", ":")).encode("utf-8")
        sys.stdout.buffer.write(b"ERR\\0" + payload)
        sys.stdout.buffer.flush()
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
