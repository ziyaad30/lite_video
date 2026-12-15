"""Execute every real GGUF timestep/AdaLN MLP with bounded GPU residency.

PyCharm Run friendly. One AdaLN module is staged at a time; each linear
weight is moved to CUDA only for its operation and released immediately.
No VAE, transformer block, full model, or intermediate file is created.
"""
from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ...management.settings import LTX_GGUF

BLOCK = 1
VIDEO_TIMESTEP = 0.35
AUDIO_TIMESTEP = 0.65
VIDEO_SIGMA = 0.35
AUDIO_SIGMA = 0.65
TIMESTEP_SCALE = 1000.0
AV_TIMESTEP_SCALE = 1000.0
DTYPE = torch.float16
DEVICE = torch.device("cuda")


def read_config(reader):
    field = reader.fields.get("config")
    if field is None:
        raise RuntimeError("gguf_config_missing")
    raw = field.contents()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw).get("transformer", {})


def index_tensors(reader):
    return {str(t.name): t for t in reader.tensors}


def shape_of(tensor):
    return tuple(reversed([int(v) for v in tensor.shape]))


def tensor_cpu(tensor):
    tensor_type = str(tensor.tensor_type.name)
    if tensor_type not in ("F32", "BF16"):
        raise RuntimeError("unsupported_adaln_tensor_type:" + tensor_type + ":" + str(tensor.name))
    arr = np.asarray(tensor.data)
    logical_shape = shape_of(tensor)
    if tensor_type == "BF16":
        # GGUFReader exposes BF16 payloads as raw uint8 bytes. Restore the
        # original 16-bit BF16 bit patterns before converting to float32.
        if arr.nbytes != math.prod(logical_shape) * 2:
            raise RuntimeError("bf16_payload_size_mismatch:" + str(tensor.name))
        bits = arr.view(np.uint16).reshape(logical_shape)
        values = torch.from_numpy(np.array(bits, copy=True)).view(torch.bfloat16)
        result = values.to(dtype=torch.float32)
    else:
        result = torch.from_numpy(np.array(arr.reshape(logical_shape), dtype=np.float32, copy=True))
    if not bool(torch.isfinite(result).all().item()):
        raise RuntimeError("non_finite_adaln_tensor:" + str(tensor.name))
    return result


def stage_f16(tensor):
    cpu = tensor_cpu(tensor)
    gpu = cpu.to(device=DEVICE, dtype=DTYPE, non_blocking=False)
    del cpu
    return gpu


def linear_from_tensors(x, tensors, prefix, layer):
    w_name = f"{prefix}.emb.timestep_embedder.{layer}.weight" if layer != "linear" else f"{prefix}.linear.weight"
    b_name = f"{prefix}.emb.timestep_embedder.{layer}.bias" if layer != "linear" else f"{prefix}.linear.bias"
    weight = stage_f16(tensors[w_name])
    bias = stage_f16(tensors[b_name]).reshape(-1)
    y = F.linear(x, weight, bias)
    del weight, bias
    return y


def sinusoidal_timestep(value):
    # LTX Timesteps: 256 channels, flip_sin_to_cos=True,
    # downscale_freq_shift=0, max_period=10000.
    t = torch.tensor([value], device=DEVICE, dtype=torch.float32)
    half = 128
    exponent = -math.log(10000.0) * torch.arange(
        0, half, device=DEVICE, dtype=torch.float32
    ) / half
    phase = t[:, None] * torch.exp(exponent)[None, :]
    return torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1).to(DTYPE)


def run_adaln(tensors, prefix, width, coefficient, timestep_value):
    required = [
        f"{prefix}.emb.timestep_embedder.linear_1.weight",
        f"{prefix}.emb.timestep_embedder.linear_1.bias",
        f"{prefix}.emb.timestep_embedder.linear_2.weight",
        f"{prefix}.emb.timestep_embedder.linear_2.bias",
        f"{prefix}.linear.weight",
        f"{prefix}.linear.bias",
    ]
    missing = [name for name in required if name not in tensors]
    if missing:
        raise RuntimeError("missing_adaln_tensors:" + ",".join(missing))
    expected = {
        required[0]: (width, 256),
        required[1]: (width,),
        required[2]: (width, width),
        required[3]: (width,),
        required[4]: (coefficient * width, width),
        required[5]: (coefficient * width,),
    }
    for name, shape in expected.items():
        if shape_of(tensors[name]) != shape:
            raise RuntimeError(f"shape_mismatch:{name}:{shape_of(tensors[name])}")

    embedded = sinusoidal_timestep(timestep_value)
    h = linear_from_tensors(embedded, tensors, prefix, "linear_1")
    del embedded
    h = F.silu(h)
    h2 = linear_from_tensors(h, tensors, prefix, "linear_2")
    del h
    # AdaLayerNormSingle applies a second SiLU after the timestep embedder.
    # The embedder itself is linear_1 -> SiLU -> linear_2.
    h2 = F.silu(h2)
    output = linear_from_tensors(h2, tensors, prefix, "linear")
    del h2
    if output.shape != (1, coefficient * width):
        raise RuntimeError("adaln_output_shape_mismatch:" + prefix)
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError("non_finite_adaln_output:" + prefix)
    return output.reshape(1, 1, coefficient, width)


def add_table(output, table_tensor, rows, width):
    table = stage_f16(table_tensor)
    if tuple(table.shape) != (rows, width):
        raise RuntimeError("table_shape_mismatch:" + str(tuple(table.shape)))
    result = output + table[None, None]
    del table
    if not bool(torch.isfinite(result).all().item()):
        raise RuntimeError("non_finite_table_modulation")
    return result


@torch.inference_mode()
def main():
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        if not LTX_GGUF.is_file():
            raise FileNotFoundError(str(LTX_GGUF))
        torch.cuda.empty_cache()
        gc.collect()
        reader = GGUFReader(str(LTX_GGUF), "r")
        config = read_config(reader)
        tensors = index_tensors(reader)

        cross_adaln = bool(config.get("cross_attention_adaln", False))
        # The pinned model constructor defaults this flag to True when omitted.
        prompt_adaln = bool(config.get("use_prompt_adaln_single", True))
        if not cross_adaln:
            raise RuntimeError("checkpoint_cross_attention_adaln_disabled")
        if not prompt_adaln:
            raise RuntimeError("prompt_adaln_disabled_but_prompt_path_test_requested")

        tscale = float(config.get("timestep_scale_multiplier", 1000.0))
        avscale = float(config.get("av_ca_timestep_scale_multiplier", 1.0))
        av_factor = avscale / tscale
        if not math.isfinite(av_factor) or tscale == 0:
            raise RuntimeError("invalid_timestep_scale_config")

        video_t = VIDEO_TIMESTEP * tscale
        audio_t = AUDIO_TIMESTEP * tscale
        # Prompt AdaLN is conditioned by modality sigma, not modality timestep.
        video_prompt_t = VIDEO_SIGMA * tscale
        audio_prompt_t = AUDIO_SIGMA * tscale
        # AV gate AdaLN is conditioned by the OTHER modality's sigma.
        a2v_gate_t = AUDIO_SIGMA * tscale * av_factor
        v2a_gate_t = VIDEO_SIGMA * tscale * av_factor

        block_prefix = f"transformer_blocks.{BLOCK}."
        table_names = {
            "video_main": block_prefix + "scale_shift_table",
            "audio_main": block_prefix + "audio_scale_shift_table",
            "video_prompt": block_prefix + "prompt_scale_shift_table",
            "audio_prompt": block_prefix + "audio_prompt_scale_shift_table",
            "video_av": block_prefix + "scale_shift_table_a2v_ca_video",
            "audio_av": block_prefix + "scale_shift_table_a2v_ca_audio",
        }
        for name in table_names.values():
            if name not in tensors:
                raise RuntimeError("missing_block_table:" + name)

        specs = [
            ("video_main", "adaln_single", 4096, 9, video_t),
            ("audio_main", "audio_adaln_single", 2048, 9, audio_t),
            ("video_prompt", "prompt_adaln_single", 4096, 2, video_prompt_t),
            ("audio_prompt", "audio_prompt_adaln_single", 2048, 2, audio_prompt_t),
            ("video_av", "av_ca_video_scale_shift_adaln_single", 4096, 4, video_t),
            ("audio_av", "av_ca_audio_scale_shift_adaln_single", 2048, 4, audio_t),
            ("a2v_gate", "av_ca_a2v_gate_adaln_single", 4096, 1, a2v_gate_t),
            ("v2a_gate", "av_ca_v2a_gate_adaln_single", 2048, 1, v2a_gate_t),
        ]
        outputs = {}
        output_info = {}
        torch.cuda.reset_peak_memory_stats()
        for label, prefix, width, coefficient, timestep in specs:
            out = run_adaln(tensors, prefix, width, coefficient, timestep)
            outputs[label] = out
            output_info[label] = {
                "shape": list(out.shape),
                "finite": bool(torch.isfinite(out).all().item()),
                "absmax": round(float(out.abs().max().item()), 6),
            }
            # Release each module's temporary activations before the next one.
            torch.cuda.synchronize()
            gc.collect()

        # Apply the actual block-1 learned tables, including the distinct
        # A2V/V2A slices and opposite-modality gate timestep paths.
        combined = {}
        combined["video_main"] = add_table(
            outputs["video_main"], tensors[table_names["video_main"]], 9, 4096
        )
        combined["audio_main"] = add_table(
            outputs["audio_main"], tensors[table_names["audio_main"]], 9, 2048
        )
        combined["video_prompt"] = add_table(
            outputs["video_prompt"], tensors[table_names["video_prompt"]], 2, 4096
        )
        combined["audio_prompt"] = add_table(
            outputs["audio_prompt"], tensors[table_names["audio_prompt"]], 2, 2048
        )

        v_av = stage_f16(tensors[table_names["video_av"]])
        a_av = stage_f16(tensors[table_names["audio_av"]])
        combined["video_a2v_scale_shift"] = outputs["video_av"][:, :, :2] + v_av[None, None, :2]
        combined["video_v2a_kv_scale_shift"] = outputs["video_av"][:, :, 2:4] + v_av[None, None, 2:4]
        combined["audio_a2v_kv_scale_shift"] = outputs["audio_av"][:, :, :2] + a_av[None, None, :2]
        combined["audio_v2a_scale_shift"] = outputs["audio_av"][:, :, 2:4] + a_av[None, None, 2:4]
        combined["a2v_gate"] = outputs["a2v_gate"] + v_av[None, None, 4:5]
        combined["v2a_gate"] = outputs["v2a_gate"] + a_av[None, None, 4:5]
        if not all(bool(torch.isfinite(v).all().item()) for v in combined.values()):
            raise RuntimeError("non_finite_combined_adaln")
        torch.cuda.synchronize()

        result = {
            "status": "ok",
            "test": "gguf_adaln_timestep",
            "block": BLOCK,
            "dtype": str(DTYPE),
            "config": {
                "timestep_scale_multiplier": tscale,
                "av_ca_timestep_scale_multiplier": avscale,
                "av_ca_factor": av_factor,
                "cross_attention_adaln": cross_adaln,
                "use_prompt_adaln_single": prompt_adaln,
                "use_prompt_adaln_single_source": (
                    "checkpoint" if "use_prompt_adaln_single" in config else "model_default_true"
                ),
            },
            "inputs_scaled": {
                "video_timestep": video_t,
                "audio_timestep": audio_t,
                "video_prompt_sigma": video_prompt_t,
                "audio_prompt_sigma": audio_prompt_t,
                "a2v_gate_audio_sigma": a2v_gate_t,
                "v2a_gate_video_sigma": v2a_gate_t,
            },
            "real_gguf_adaln_outputs": output_info,
            "combined_table_outputs": {
                key: list(value.shape) for key, value in combined.items()
            },
            "finite": True,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
        print(json.dumps(result, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "gguf_adaln_timestep",
            "error_type": type(exc).__name__,
            "error": str(exc)[:220],
        }, separators=(",", ":")))
        return 1
    finally:
        try:
            del outputs, combined
        except UnboundLocalError:
            pass
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
