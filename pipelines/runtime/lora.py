"""Low-memory LoRA access for the reusable LTX-2.3 pipelines.

This is a behaviour-preserving port of engine/runtime/lora_runtime.py.
The reusable pipelines pass the adapter store explicitly instead of
monkeypatching global projection functions; adapter discovery, fallback,
validation timing, scaling, and projection math retain the legacy semantics.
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
            raise ValueError("lora_strength_must_be_finite")
        if not self.path.is_file():
            raise FileNotFoundError(str(self.path))

        self._handle = safe_open(str(self.path), framework="pt", device="cpu")
        self._handle.__enter__()
        self._closed = False
        try:
            # The legacy loader discovered targets from A tensors only.
            # B-only and alpha-only entries were ignored.
            keys = set(self._handle.keys())
            adapter_stems = {
                key[:-len(self.A_SUFFIX)] for key in keys
                if key.endswith(self.A_SUFFIX)
            }
            if not adapter_stems:
                raise RuntimeError("lora_adapter_targets_not_found")

            modules: dict[str, dict[str, tuple[int, ...] | bool]] = {}
            for stem in adapter_stems:
                a_key = stem + self.A_SUFFIX
                b_key = stem + self.B_SUFFIX
                alpha_key = stem + self.ALPHA_SUFFIX
                parts: dict[str, tuple[int, ...] | bool] = {
                    "A": tuple(int(v) for v in self._handle.get_slice(a_key).get_shape())
                }
                if b_key in keys:
                    parts["B"] = tuple(
                        int(v) for v in self._handle.get_slice(b_key).get_shape()
                    )
                if alpha_key in keys:
                    # Do not validate alpha shape here. The old loader used
                    # Tensor.item() inside try/except, so any unreadable or
                    # multi-element alpha fell back to alpha=rank.
                    parts["alpha"] = True
                modules[stem] = parts

            self.modules = modules
            self.module_count = len(modules)
        except Exception:
            self.close()
            raise

    def max_pair_bytes(self, block_prefix: str) -> int:
        maximum = 0
        for stem, parts in self.modules.items():
            if not stem.startswith(block_prefix):
                continue
            a_shape = parts["A"]
            b_shape = parts.get("B")
            elements = math.prod(a_shape)
            if isinstance(b_shape, tuple):
                elements += math.prod(b_shape)
            maximum = max(maximum, elements * 2)
        return maximum

    def apply(
        self,
        x: torch.Tensor,
        base_output: torch.Tensor,
        target: str,
        expected_shape: tuple[int, int],
    ) -> torch.Tensor:
        # Match the legacy loader: even strength=0 still resolves and validates
        # the adapter tensors when the corresponding projection is executed.
        parts = self.modules.get(target)
        if parts is None:
            return base_output

        a_cpu = self._handle.get_tensor(target + self.A_SUFFIX)
        b_cpu = self._handle.get_tensor(target + self.B_SUFFIX)
        rank = int(a_cpu.shape[0])

        # Legacy alpha parsing: absent or unreadable alpha defaults to rank.
        alpha = float(rank)
        if "alpha" in parts:
            try:
                alpha = float(
                    self._handle.get_tensor(target + self.ALPHA_SUFFIX).float().item()
                )
            except Exception:
                pass
        factor = (alpha / rank) * self.scale

        # The old implementation checked B against the actual projection
        # output width at application time; it did not prevalidate A/B shapes
        # while opening the adapter.
        if tuple(b_cpu.shape) != (base_output.shape[-1], a_cpu.shape[0]):
            raise RuntimeError("lora_runtime_shape_mismatch:" + target)

        a = a_cpu.to(device=x.device, dtype=x.dtype)
        b = b_cpu.to(device=x.device, dtype=x.dtype)
        delta = F.linear(F.linear(x, a), b) * factor
        result = base_output + delta.to(base_output.dtype)
        del a_cpu, b_cpu, a, b, delta
        return result

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            self._handle.__exit__(None, None, None)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
