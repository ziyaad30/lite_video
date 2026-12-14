#!/usr/bin/env python
"""T2V conditioning/sampler diagnostic using the existing engine.t2v_pipeline path.

This wrapper leaves engine/t2v_pipeline.py untouched. Without --lora it delegates
directly to that T2V path. With --lora it instruments the same paired-stream
linear projections used by the I2V diagnostic, then validates adapter coverage.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def install_lora_runtime(lora_path: Path, strength: float):
    """Install LoRA at the exact projection entry points used by execute_block."""
    import torch.nn.functional as F
    from safetensors import safe_open
    from engine.runtime import video_block_prefix as video_block
    from engine.runtime import audio_block_prefix as audio_block
    from engine.runtime import bidirectional_av_cross_attention as av_block
    from engine.runtime import video_audio_ffn as ffn_block
    from engine.runtime.video_attn1 import linear_from_gguf as base_linear

    handle = safe_open(str(lora_path), framework="pt", device="cpu")
    handle.__enter__()
    keys = set(handle.keys())
    adapter_stems = {
        key[:-len(".lora_A.weight")] for key in keys
        if key.endswith(".lora_A.weight")
    }
    alpha = {}
    for key in keys:
        if key.endswith(".alpha"):
            try:
                alpha[key[:-6]] = float(handle.get_tensor(key).float().item())
            except Exception:
                pass
    applied = {}

    def lora_linear(x, tensors, stem, device):
        output = base_linear(x, tensors, stem, device)
        weight = tensors.get(stem + ".weight")
        if weight is None:
            return output
        target = str(weight.name)
        if not target.startswith("transformer_blocks."):
            return output
        adapter_stem = "diffusion_model." + target.removesuffix(".weight")
        if adapter_stem not in adapter_stems:
            return output
        a_cpu = handle.get_tensor(adapter_stem + ".lora_A.weight")
        b_cpu = handle.get_tensor(adapter_stem + ".lora_B.weight")
        rank = int(a_cpu.shape[0])
        scale = alpha.get(adapter_stem, float(rank)) / rank
        if tuple(b_cpu.shape) != (output.shape[-1], a_cpu.shape[0]):
            raise RuntimeError("lora_runtime_shape_mismatch:" + adapter_stem)
        a = a_cpu.to(device=x.device, dtype=x.dtype)
        b = b_cpu.to(device=x.device, dtype=x.dtype)
        delta = F.linear(F.linear(x, a), b) * (scale * strength)
        result = output + delta.to(output.dtype)
        applied[adapter_stem] = applied.get(adapter_stem, 0) + 1
        del a_cpu, b_cpu, a, b, delta
        return result

    modules = (video_block, audio_block, av_block, ffn_block)
    originals = [(module, module.linear_from_gguf) for module in modules]
    for module in modules:
        module.linear_from_gguf = lora_linear
    return {
        "handle": handle,
        "originals": originals,
        "applied": applied,
        "adapter_stems": adapter_stems,
        "strength": float(strength),
    }


def restore_lora_runtime(state):
    if state is None:
        return
    for module, original in state["originals"]:
        module.linear_from_gguf = original
    state["handle"].__exit__(None, None, None)


class _ProgressStderr:
    """Pass through stderr while adding the cumulative LoRA count to block JSON."""
    def __init__(self, target, lora_state):
        self.target = target
        self.lora_state = lora_state
        self.pending = ""
        self.encoding = getattr(target, "encoding", "utf-8")

    def write(self, value):
        self.pending += value
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self._write_line(line)
        return len(value)

    def _write_line(self, line):
        try:
            item = json.loads(line)
            if item.get("event") == "block_progress":
                item["lora_targets_applied"] = len(self.lora_state["applied"])
                line = json.dumps(item, separators=(",", ":"))
        except (ValueError, TypeError):
            pass
        self.target.write(line + "\n")

    def flush(self):
        if self.pending:
            self._write_line(self.pending)
            self.pending = ""
        self.target.flush()

    def isatty(self):
        return self.target.isatty()

    def fileno(self):
        return self.target.fileno()


def _selected_adapter_targets(adapter_stems, blocks):
    selected = set()
    for stem in adapter_stems:
        try:
            block = int(stem.split("transformer_blocks.", 1)[1].split(".", 1)[0])
        except (IndexError, ValueError):
            continue
        if block in blocks:
            selected.add(stem)
    return selected


def main():
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument("--lora", type=Path, default=None)
    wrapper.add_argument("--lora-strength", type=float, default=1.0)
    lora_args, engine_argv = wrapper.parse_known_args()

    if not math.isfinite(lora_args.lora_strength):
        raise ValueError("lora_strength_must_be_finite")
    if lora_args.lora is None:
        if lora_args.lora_strength != 1.0:
            raise ValueError("--lora-strength_requires_--lora")
        import engine.t2v_pipeline as generation
        sys.argv = [sys.argv[0], *engine_argv]
        return generation.main()

    if not lora_args.lora.is_file():
        raise FileNotFoundError(str(lora_args.lora))

    step_parser = argparse.ArgumentParser(add_help=False)
    step_parser.add_argument("--steps", type=int, default=2)
    step_args, _ = step_parser.parse_known_args(engine_argv)
    if step_args.steps <= 0:
        raise ValueError("steps_must_be_positive")

    import engine.t2v_pipeline as generation
    blocks_parser = argparse.ArgumentParser(add_help=False)
    blocks_parser.add_argument("--blocks", default=generation.DEFAULT_BLOCKS)
    blocks_args, _ = blocks_parser.parse_known_args(engine_argv)
    blocks = generation.parse_blocks(blocks_args.blocks)

    lora_state = install_lora_runtime(lora_args.lora, lora_args.lora_strength)
    print(json.dumps({
        "event": "lora_enabled",
        "path": str(lora_args.lora),
        "strength": lora_args.lora_strength,
        "adapter_targets": len(lora_state["adapter_stems"]),
    }), file=sys.stderr, flush=True)

    original_stderr = sys.stderr
    captured_stdout = StringIO()
    return_code = 1
    generation_text = ""
    try:
        sys.stderr = _ProgressStderr(original_stderr, lora_state)
        sys.argv = [sys.argv[0], *engine_argv]
        with redirect_stdout(captured_stdout):
            return_code = generation.main()
        sys.stderr.flush()
        generation_text = captured_stdout.getvalue()
    finally:
        sys.stderr.flush()
        sys.stderr = original_stderr

    expected = _selected_adapter_targets(lora_state["adapter_stems"], blocks)
    applied = lora_state["applied"]
    used = set(applied)
    lora_summary = {
        "enabled": True,
        "strength": lora_state["strength"],
        "adapter_targets": len(expected),
        "all_model_adapter_targets": len(lora_state["adapter_stems"]),
        "targets_applied": len(used),
        "missing_targets": len(expected - used),
        "unexpected_targets": len(used - expected),
        "repeat_call_mismatches": sum(
            1 for stem in expected if applied.get(stem, 0) != step_args.steps
        ),
        "passed": bool(expected) and used == expected
                  and all(applied.get(stem, 0) == step_args.steps for stem in expected)
                  and not (used - expected),
    }
    restore_lora_runtime(lora_state)

    lines = [line for line in generation_text.splitlines() if line.strip()]
    if lines:
        try:
            result = json.loads(lines[-1])
        except ValueError:
            sys.stdout.write(generation_text)
            print(json.dumps({"status": "error", "test": "t2v_conditioning_sampler",
                              "error": "generation_result_json_invalid",
                              "lora": lora_summary}, separators=(",", ":")))
            return 1
        result["test"] = "t2v_conditioning_video_audio_lora"
        result["lora"] = lora_summary
        if not lora_summary["passed"]:
            result["status"] = "error"
        print(json.dumps(result, separators=(",", ":")))
    else:
        print(json.dumps({"status": "error", "test": "t2v_conditioning_sampler",
                          "error": "generation_result_missing",
                          "lora": lora_summary}, separators=(",", ":")))
        return 1
    return 0 if return_code == 0 and lora_summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
