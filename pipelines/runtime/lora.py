"""Low-memory access to the validated LTX-2.3 LoRA adapter.

Adapter tensors remain memory-mapped on CPU. Only the A/B pair for the
currently executing GGUF projection is materialized and staged on the active
device. No merged or full-transformer weights are created.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


class LoRAStore:
    A_SUFFIX = ".lora_A.weight"
    B_SUFFIX = ".lora_B.weight"
    ALPHA_SUFFIX = ".alpha"

    def __init__(self, path: str | Path, scale: float = 1.0):
        self.path = Path(path).expanduser()
        self.scale = float(scale)
        if not math.isfinite(self.scale):
            raise ValueError("lora_scale_must_be_finite")
        if not self.path.is_file():
            raise FileNotFoundError(str(self.path))
        self._handle = safe_open(str(self.path), framework="pt", device="cpu")
        self._handle.__enter__()
        self._closed = False
        keys = set(self._handle.keys())
        modules: dict[str, dict[str, tuple[int, ...]]] = {}
        for key in keys:
            for suffix, part in (
                (self.A_SUFFIX, "A"), (self.B_SUFFIX, "B"),
                (self.ALPHA_SUFFIX, "alpha"),
            ):
                if key.endswith(suffix):
                    stem = key[:-len(suffix)]
                    modules.setdefault(stem, {})[part] = tuple(
                        int(v) for v in self._handle.get_slice(key).get_shape()
                    )
                    break
        self.modules = modules
        if not modules:
            self.close()
            raise ValueError("lora_adapter_has_no_supported_modules")
        incomplete = [
            stem for stem, parts in modules.items()
            if not {"A", "B", "alpha"}.issubset(parts)
        ]
        if incomplete:
            self.close()
            raise ValueError("lora_adapter_has_incomplete_modules:" + str(len(incomplete)))
        for stem, parts in modules.items():
            a, b, alpha = parts["A"], parts["B"], parts["alpha"]
            if len(a) != 2 or len(b) != 2 or a[0] != b[1] or math.prod(alpha) != 1:
                self.close()
                raise ValueError("lora_adapter_shape_invalid:" + stem)
        self.module_count = len(modules)

    def max_pair_bytes(self, block_prefix: str) -> int:
        maximum = 0
        for stem, parts in self.modules.items():
            if stem.startswith(block_prefix):
                maximum = max(
                    maximum,
                    (math.prod(parts["A"]) + math.prod(parts["B"])) * 2,
                )
        return maximum

    def apply(self, x: torch.Tensor, base_output: torch.Tensor,
              target: str, expected_shape: tuple[int, int]) -> torch.Tensor:
        if self.scale == 0.0:
            return base_output
        parts = self.modules.get(target)
        if parts is None:
            return base_output
        a_shape, b_shape = parts["A"], parts["B"]
        expected_a = (a_shape[0], expected_shape[1])
        expected_b = (expected_shape[0], a_shape[0])
        if a_shape != expected_a or b_shape != expected_b:
            raise RuntimeError(
                f"lora_projection_shape_mismatch:{target}:"
                f"A={a_shape}:B={b_shape}:base={expected_shape}"
            )
        a_cpu = self._handle.get_tensor(target + self.A_SUFFIX)
        b_cpu = self._handle.get_tensor(target + self.B_SUFFIX)
        alpha_tensor = self._handle.get_tensor(target + self.ALPHA_SUFFIX)
        alpha = float(alpha_tensor.reshape(-1)[0].item())
        rank = int(a_shape[0])
        if not math.isfinite(alpha) or rank <= 0:
            raise RuntimeError("lora_alpha_or_rank_invalid:" + target)
        a = a_cpu.to(device=x.device, dtype=x.dtype)
        b = b_cpu.to(device=x.device, dtype=x.dtype)
        hidden = F.linear(x, a)
        delta = F.linear(hidden, b)
        factor = (alpha / rank) * self.scale
        result = base_output + delta.to(dtype=base_output.dtype) * factor
        del a_cpu, b_cpu, alpha_tensor, a, b, hidden, delta
        return result

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            self._handle.__exit__(None, None, None)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
