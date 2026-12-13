"""Validate real LTX-2.3 GGUF video/audio output heads and one Euler update.

Uses real final-head and timestep-embedding weights with synthetic hidden states.
This is an isolated output-head contract test, NOT a full transformer denoising step.
No VAE, transformer blocks, Gemma runtime, or intermediate files are loaded/written.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import LTX_GGUF

SIGMA, SIGMA_NEXT = 1.0, 0.99375
VIDEO_WIDTH, AUDIO_WIDTH, OUT_CHANNELS = 4096, 2048, 128


def tensor_map(reader):
    wanted = {
        "scale_shift_table", "proj_out.weight", "proj_out.bias",
        "audio_scale_shift_table", "audio_proj_out.weight", "audio_proj_out.bias",
    }
    for prefix in ("adaln_single", "audio_adaln_single"):
        base = prefix + ".emb.timestep_embedder."
        wanted.update(base + x for x in (
            "linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias"
        ))
    result = {}
    for item in reader.tensors:
        if item.name in wanted:
            result[item.name] = item
    missing = sorted(wanted - result.keys())
    if missing:
        raise RuntimeError("missing_output_head_tensors:" + ",".join(missing))
    return result


def f32(item, device, dtype):
    if str(item.tensor_type.name) != "F32":
        raise RuntimeError("expected_f32:" + str(item.name))
    shape = tuple(reversed([int(x) for x in item.shape]))
    array = np.asarray(item.data).reshape(shape)
    if not np.isfinite(array).all():
        raise RuntimeError("non_finite_weight:" + str(item.name))
    return torch.from_numpy(np.array(array, copy=True)).to(device=device, dtype=dtype)


def timestep_embedding(tensors, prefix, width, device, dtype):
    base = prefix + ".emb.timestep_embedder."
    t = torch.tensor([SIGMA * 1000.0], device=device, dtype=torch.float32)
    half = 128
    exponent = -math.log(10000.0) * torch.arange(
        half, device=device, dtype=torch.float32
    ) / half
    phase = t[:, None] * torch.exp(exponent)[None, :]
    x = torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1).to(dtype)
    w1, b1 = f32(tensors[base+"linear_1.weight"],device,dtype), f32(tensors[base+"linear_1.bias"],device,dtype)
    x = F.silu(F.linear(x,w1,b1))
    del w1,b1
    w2, b2 = f32(tensors[base+"linear_2.weight"],device,dtype), f32(tensors[base+"linear_2.bias"],device,dtype)
    x = F.linear(x,w2,b2)
    del w2,b2
    if tuple(x.shape) != (1,width) or not bool(torch.isfinite(x).all()):
        raise RuntimeError("timestep_embedding_invalid:"+prefix)
    return x[:,None,:]


def output_head(hidden, embedding, tensors, prefix, width, eps, device, dtype):
    table_name = "scale_shift_table" if prefix == "" else "audio_scale_shift_table"
    proj_name = "proj_out" if prefix == "" else "audio_proj_out"
    table = f32(tensors[table_name],device,dtype)
    weight = f32(tensors[proj_name+".weight"],device,dtype)
    bias = f32(tensors[proj_name+".bias"],device,dtype)
    if tuple(table.shape)!=(2,width) or tuple(weight.shape)!=(OUT_CHANNELS,width) or tuple(bias.shape)!=(OUT_CHANNELS,):
        raise RuntimeError("output_head_shape_mismatch:"+proj_name)
    shift = table[0][None,None,:] + embedding
    scale = table[1][None,None,:] + embedding
    norm = F.layer_norm(hidden,(width,),eps=eps)
    result = F.linear(norm*(1.0+scale)+shift,weight,bias)
    del table,weight,bias,shift,scale,norm
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("output_head_non_finite:"+proj_name)
    return result


@torch.inference_mode()
def main():
    reader = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        device = torch.device("cuda",torch.cuda.current_device())
        dtype = torch.float16
        reader = GGUFReader(str(LTX_GGUF),"r")
        raw = reader.fields.get("config")
        if raw is None:
            raise RuntimeError("gguf_config_missing")
        config = raw.contents()
        if isinstance(config,bytes):
            config=config.decode("utf-8")
        config=json.loads(config).get("transformer",{})
        eps=float(config.get("norm_eps",1e-6))
        tensors=tensor_map(reader)
        torch.manual_seed(1234)
        cases = (
            ("video",VIDEO_WIDTH,"adaln_single","scale_shift_table","proj_out"),
            ("audio",AUDIO_WIDTH,"audio_adaln_single","audio_scale_shift_table","audio_proj_out"),
        )
        results={}
        for label,width,adaln_prefix,table,proj in cases:
            emb=timestep_embedding(tensors,adaln_prefix,width,device,dtype)
            hidden=torch.randn((1,7,width),device=device,dtype=dtype)
            sample=torch.randn((1,OUT_CHANNELS,1,1,7),device=device,dtype=dtype) if label=="video" else torch.randn((1,OUT_CHANNELS,7,1),device=device,dtype=dtype)
            velocity=output_head(hidden,emb,tensors,"" if label=="video" else "audio",width,eps,device,dtype)
            if label=="video":
                velocity=velocity.reshape(1,1,1,7,OUT_CHANNELS).permute(0,4,1,2,3).contiguous()
            else:
                velocity=velocity.reshape(1,7,OUT_CHANNELS).permute(0,2,1).unsqueeze(-1).contiguous()
            x0=sample-SIGMA*velocity
            updated=sample+((sample-x0)/SIGMA)*(SIGMA_NEXT-SIGMA)
            changed=not torch.equal(sample,updated)
            if not bool(torch.isfinite(x0).all() and torch.isfinite(updated).all()) or not changed:
                raise RuntimeError("euler_update_invalid:"+label)
            results[label]={
                "hidden_shape":[1,7,width],"velocity_shape":list(velocity.shape),
                "sample_shape":list(sample.shape),"finite":True,"updated":changed,
            }
            del emb,hidden,sample,velocity,x0,updated
        torch.cuda.synchronize(device)
        print(json.dumps({
            "status":"ok","test":"real_gguf_output_heads_and_euler_contract",
            "real_gguf_weights":True,"synthetic_hidden_inputs":True,
            "sigma":SIGMA,"sigma_next":SIGMA_NEXT,"cfg":False,
            "norm_eps":eps,"modalities":results,
            "peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device)),
        },separators=(",",":")))
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","test":"real_gguf_output_heads_and_euler_contract",
            "error_type":type(exc).__name__,"error":str(exc)[:220]},separators=(",",":")))
        return 1
    finally:
        if reader is not None:
            del reader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__=="__main__":
    raise SystemExit(main())
