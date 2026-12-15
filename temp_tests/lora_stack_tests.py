# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
"""Reusable CPU-only tests for additive multi-adapter LoRA stacking.

Run from the repository root:
    python temp_tests\\lora_stack_tests.py

Creates tiny temporary safetensors adapters; does not load model weights,
use CUDA, modify checkpoints, or write persistent test artifacts.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from pipelines.runtime.lora import LoRAStack


TARGET_A = "diffusion_model.transformer_blocks.0.attn1.to_q"
TARGET_B = "diffusion_model.transformer_blocks.0.attn1.to_k"


def _write_adapter(root: Path, name: str, tensors: dict[str, torch.Tensor]) -> Path:
    path = root / name
    save_file(tensors, str(path))
    return path


def _pair(target: str, matrix: torch.Tensor, alpha: float = 2.0):
    return {
        target + ".lora_A.weight": torch.eye(2, dtype=torch.float32),
        target + ".lora_B.weight": matrix.float(),
        target + ".alpha": torch.tensor([alpha], dtype=torch.float32),
    }


def main() -> int:
    checks = {}
    with tempfile.TemporaryDirectory(prefix="lora_stack_") as temp:
        root = Path(temp)
        first = _write_adapter(root, "first.safetensors", {
            **_pair(TARGET_A, torch.diag(torch.tensor([2.0, 3.0]))),
            **_pair(TARGET_B, torch.diag(torch.tensor([1.0, 2.0]))),
        })
        second = _write_adapter(root, "second.safetensors", {
            **_pair(TARGET_A, torch.diag(torch.tensor([4.0, 5.0]))),
        })

        x = torch.tensor([[[1.0, 2.0]]], dtype=torch.float32)
        base = torch.zeros_like(x)
        with LoRAStack([first, second], [1.0, 0.5]) as stack:
            assert stack.adapter_count == 2
            assert stack.module_count == 3
            actual_a = stack.apply(x, base, TARGET_A, (2, 2))
            actual_b = stack.apply(x, base, TARGET_B, (2, 2))
            expected_a = torch.tensor([[[4.0, 11.0]]])
            expected_b = torch.tensor([[[1.0, 4.0]]])
            assert torch.allclose(actual_a, expected_a)
            assert torch.allclose(actual_b, expected_b)
            assert torch.isfinite(actual_a).all() and torch.isfinite(actual_b).all()
            checks["same_target_deltas_add"] = True
            checks["different_targets_stack"] = True
            checks["per_adapter_strength"] = True
            checks["finite_outputs"] = True

        assert stack._closed
        assert all(store._closed for store in stack.stores)
        checks["all_handles_closed"] = True

        # A single adapter remains a valid stack, preserving existing usage.
        with LoRAStack(first) as single:
            assert single.adapter_count == 1
            assert torch.allclose(
                single.apply(x, base, TARGET_A, (2, 2)),
                torch.tensor([[[2.0, 6.0]]]),
            )
            checks["single_adapter_compatibility"] = True

        try:
            LoRAStack([first, first])
        except ValueError as exc:
            assert str(exc) == "duplicate_lora_adapter_path"
            checks["duplicate_path_rejected"] = True
        else:
            raise AssertionError("duplicate adapter path was accepted")

        try:
            LoRAStack([first, second], [1.0])
        except ValueError as exc:
            assert str(exc) == "lora_stack_path_scale_count_mismatch"
            checks["scale_count_validation"] = True
        else:
            raise AssertionError("mismatched scale count was accepted")

    print(json.dumps({
        "status": "ok",
        "test": "lora_stack",
        "checks": checks,
        "check_count": len(checks),
        "adapter_count": 2,
        "cuda_used": False,
        "temporary_files_only": True,
        "full_transformer_loaded": False,
    }, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
