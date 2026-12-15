"""Low-memory LoRA access for the reusable LTX-2.3 pipelines.

This is a behaviour-preserving port of engine/runtime/lora_runtime.py.
The reusable pipelines pass the adapter store explicitly instead of
monkeypatching global projection functions; adapter discovery, fallback,
validation timing, scaling, and projection math retain the legacy semantics.
"""
# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
from __future__ import annotations

import math
import re
from pathlib import Path


_LTX23_MODULES = (
    "audio_to_video_attn", "video_to_audio_attn",
    "audio_attn1", "audio_attn2", "audio_ff",
    "attn1", "attn2", "ff",
)


def canonical_lora_stem(stem: str) -> str:
    """Map standard ComfyUI LTX-2.3 LoRA keys onto Sulphur GGUF projections."""
    prefix = "lora_unet_model_transformer_blocks_"
    if not stem.startswith(prefix):
        return stem
    encoded = stem[len(prefix):]
    match = re.match(r"^(\d+)_(.+)$", encoded)
    if not match:
        return stem
    block, tail = match.groups()
    for module in _LTX23_MODULES:
        marker = module + "_"
        if not tail.startswith(marker):
            continue
        projection = tail[len(marker):]
        if projection.startswith("to_out_"):
            projection = "to_out." + projection[len("to_out_"):]
        elif projection.startswith("net_"):
            projection = "net." + projection[len("net_"):]
        return f"diffusion_model.transformer_blocks.{block}.{module}.{projection.replace('_', '.') if projection.startswith('net.') else projection}"
    return stem

import torch
import torch.nn.functional as F
from safetensors import safe_open


class LoRAStore:
    # Support both Diffusers/Comfy A/B and Kohya-style down/up safetensors.
    FORMATS = ((".lora_A.weight", ".lora_B.weight"),
               (".lora_down.weight", ".lora_up.weight"))
    ALPHA_SUFFIX = ".alpha"

    def __init__(self, path: str | Path, scale: float = 1.0):
        self.path = Path(path)
        if not math.isfinite(scale):
            raise ValueError("lora_strength_must_be_finite")
        self.scale = float(scale)
        if not self.path.is_file():
            raise FileNotFoundError(str(self.path))

        self._handle = safe_open(str(self.path), framework="pt", device="cpu")
        self._handle.__enter__()
        self._closed = False
        try:
            # The legacy loader discovered targets from A tensors only.
            # B-only and alpha-only entries were ignored.
            keys = set(self._handle.keys())
            source_formats = {}
            for a_suffix, b_suffix in self.FORMATS:
                for key in keys:
                    if key.endswith(a_suffix):
                        source_formats[key[:-len(a_suffix)]] = (a_suffix, b_suffix)
            source_stems = set(source_formats)
            if not source_stems:
                raise RuntimeError("lora_adapter_targets_not_found")

            modules: dict[str, dict[str, tuple[int, ...] | bool]] = {}
            self.source_stems: dict[str, str] = {}
            for source_stem in source_stems:
                target = canonical_lora_stem(source_stem)
                if target in self.source_stems:
                    raise RuntimeError("duplicate_lora_target:" + target)
                self.source_stems[target] = source_stem
                a_suffix, b_suffix = source_formats[source_stem]
                a_key = source_stem + a_suffix
                b_key = source_stem + b_suffix
                alpha_key = source_stem + self.ALPHA_SUFFIX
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
                modules[target] = parts

            self.modules = modules
            self.source_formats = source_formats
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

        source_stem = self.source_stems[target]
        a_suffix, b_suffix = self.source_formats[source_stem]
        a_cpu = self._handle.get_tensor(source_stem + a_suffix)
        b_cpu = self._handle.get_tensor(source_stem + b_suffix)
        rank = int(a_cpu.shape[0])

        # Legacy alpha parsing: absent or unreadable alpha defaults to rank.
        alpha = float(rank)
        if "alpha" in parts:
            try:
                alpha = float(
                    self._handle.get_tensor(source_stem + self.ALPHA_SUFFIX).float().item()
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



class LoRAStack:
    """Apply multiple LoRA adapters additively without merging their weights.

    Adapter factors are still loaded only for the active projection. Each
    adapter contributes B(A(x)) * (alpha / rank) * its configured strength.
    """

    def __init__(self, paths, scales: float | list[float] | tuple[float, ...] = 1.0):
        if isinstance(paths, (str, Path)):
            normalized_paths = [Path(paths)]
        else:
            normalized_paths = [Path(path) for path in paths]
        if not normalized_paths:
            raise ValueError("lora_stack_requires_at_least_one_adapter")
        if len(set(normalized_paths)) != len(normalized_paths):
            raise ValueError("duplicate_lora_adapter_path")

        if isinstance(scales, (int, float)):
            normalized_scales = [float(scales)] * len(normalized_paths)
        else:
            normalized_scales = [float(value) for value in scales]
        if len(normalized_scales) != len(normalized_paths):
            raise ValueError("lora_stack_path_scale_count_mismatch")
        if any(not math.isfinite(value) for value in normalized_scales):
            raise ValueError("lora_strength_must_be_finite")

        self.stores = []
        self.paths = tuple(normalized_paths)
        self.scales = tuple(normalized_scales)
        self._closed = False
        try:
            for path, scale in zip(self.paths, self.scales):
                self.stores.append(LoRAStore(path, scale))
        except Exception:
            self.close()
            raise
        self.module_count = sum(store.module_count for store in self.stores)
        self.adapter_count = len(self.stores)

    def max_pair_bytes(self, block_prefix: str) -> int:
        # Stores are applied sequentially, so their peak pair residency is max,
        # not the sum across adapters.
        return max((store.max_pair_bytes(block_prefix) for store in self.stores), default=0)

    def apply(
        self,
        x: torch.Tensor,
        base_output: torch.Tensor,
        target: str,
        expected_shape: tuple[int, int],
    ) -> torch.Tensor:
        result = base_output
        for store in self.stores:
            result = store.apply(x, result, target, expected_shape)
        return result

    def close(self) -> None:
        if self._closed:
            return
        for store in reversed(self.stores):
            store.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
