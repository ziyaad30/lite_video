"""Regression checks for legacy LoRA adapter compatibility.

CPU-only. Creates tiny temporary safetensors adapters; does not touch model
weights or write persistent files.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from pipelines.runtime.lora import LoRAStore


TARGET = "diffusion_model.transformer_blocks.0.attn1.to_q"


def write_adapter(directory: Path, name: str, tensors: dict[str, torch.Tensor]) -> Path:
    path = directory / name
    save_file(tensors, str(path))
    return path


def main() -> None:
    checks = {}

    with tempfile.TemporaryDirectory(prefix="lora_legacy_") as temp:
        root = Path(temp)
        a = torch.eye(2, dtype=torch.float32)
        b = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
        x = torch.tensor([[[1.0, 2.0]]])
        base = torch.zeros_like(x)
        expected_unit = torch.tensor([[[2.0, 6.0]]])

        # Missing alpha defaults to rank: alpha/rank == 1.
        path = write_adapter(root, "missing_alpha.safetensors", {
            TARGET + ".lora_A.weight": a,
            TARGET + ".lora_B.weight": b,
        })
        with LoRAStore(path, 1.0) as store:
            output = store.apply(x, base, TARGET, (2, 2))
            assert torch.equal(output, expected_unit)
            checks["missing_alpha_rank_fallback"] = True

        # A malformed multi-value alpha was ignored by the old .item() try/except.
        path = write_adapter(root, "malformed_alpha.safetensors", {
            TARGET + ".lora_A.weight": a,
            TARGET + ".lora_B.weight": b,
            TARGET + ".alpha": torch.tensor([8.0, 9.0]),
        })
        with LoRAStore(path, 1.0) as store:
            output = store.apply(x, base, TARGET, (2, 2))
            assert torch.equal(output, expected_unit)
            checks["malformed_alpha_rank_fallback"] = True

        # A valid alpha uses alpha/rank; rank=2 and alpha=4 gives factor=2.
        path = write_adapter(root, "valid_alpha.safetensors", {
            TARGET + ".lora_A.weight": a,
            TARGET + ".lora_B.weight": b,
            TARGET + ".alpha": torch.tensor([4.0]),
        })
        with LoRAStore(path, 1.0) as store:
            output = store.apply(x, base, TARGET, (2, 2))
            assert torch.equal(output, expected_unit * 2)
            checks["valid_alpha_scaling"] = True

        # Legacy discovery starts from A keys; B-only and alpha-only entries
        # must not become independent adapter modules.
        ignored = "diffusion_model.transformer_blocks.0.attn1.unused"
        path = write_adapter(root, "ignored_orphans.safetensors", {
            TARGET + ".lora_A.weight": a,
            TARGET + ".lora_B.weight": b,
            ignored + ".lora_B.weight": b,
            ignored + ".alpha": torch.tensor(3.0),
        })
        with LoRAStore(path, 1.0) as store:
            assert store.module_count == 1
            assert ignored not in store.modules
            checks["orphan_B_and_alpha_ignored"] = True

        # A-only modules were accepted at load time; missing B failed only
        # when that target projection was actually executed.
        path = write_adapter(root, "missing_b.safetensors", {
            TARGET + ".lora_A.weight": a,
        })
        with LoRAStore(path, 1.0) as store:
            assert store.module_count == 1
            try:
                store.apply(x, base, TARGET, (2, 2))
            except Exception:
                checks["missing_B_deferred_until_apply"] = True
            else:
                raise AssertionError("missing B unexpectedly applied")

        # Strength zero still resolves the pair and therefore still exposes
        # malformed/incomplete target tensors just like the legacy hook.
        with LoRAStore(write_adapter(root, "zero_strength.safetensors", {
            TARGET + ".lora_A.weight": a,
        }), 0.0) as store:
            try:
                store.apply(x, base, TARGET, (2, 2))
            except Exception:
                checks["zero_strength_preserves_projection_validation"] = True
            else:
                raise AssertionError("zero strength bypassed missing B")

    print(json.dumps({
        "status": "ok",
        "test": "legacy_lora_compatibility",
        "checks": checks,
        "check_count": len(checks),
        "cuda_used": False,
        "temporary_files_only": True,
    }, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
