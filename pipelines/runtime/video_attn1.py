#!/usr/bin/env python
"""Run a real GGUF-backed video self-attention core on small synthetic activations and an explicit latent patch grid.

Loads only attn1 parameters from one GGUF block. Quantized matrices are
dequantized on CPU, converted to FP16, staged one at a time on CUDA for their
linear operation, then released. This validates real checkpoint projections
and SDPA with split RoPE using patch coordinates derived from latent geometry; the surrounding transformer block is incomplete.
JSON progress is written to stderr; one aggregate result goes to stdout.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize
from pipelines.runtime.ltx_video_rope import make_video_patch_position_grid, video_split_rope_frequencies, apply_video_split_rope

BLOCK_RE = re.compile(r"(?:^|\.)transformer_blocks\.(\d+)\.(.+)$")
DEFAULT_GGUF = r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf"
WIDTH = 4096
HEADS = 32
HEAD_DIM = 128
MODULES = ("attn1", "attn2")


# Successful finite checks are cached only for the active reader lifetime.
# Reader-owned tensor objects stay alive while the reader is open, so id(tensor)
# is stable and cannot be reused during that lifetime.
_VALIDATED_TENSOR_IDS = set()


def reset_cpu_values_validation_cache() -> None:
    """Clear finite-check results when a new GGUF reader is opened."""
    _VALIDATED_TENSOR_IDS.clear()


class ProjectionTensors(dict):
    """GGUF projection map with optional adapter context (not tensor entries)."""
    def __init__(self, *args, lora_store=None, lora_prefix=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.lora_store = lora_store
        self.lora_prefix = lora_prefix


class GGUFNameIndex:
    """One-pass index of GGUF tensor references by full name and block module."""
    def __init__(self, reader):
        reset_cpu_values_validation_cache()
        self.by_name = {}
        self.by_module = {}
        for tensor in reader.tensors:
            name = str(tensor.name)
            self.by_name[name] = tensor
            parts = name.split(".")
            if len(parts) >= 4 and parts[0] == "transformer_blocks":
                prefix = ".".join(parts[:3]) + "."
                self.by_module.setdefault(prefix, {})[name[len(prefix):]] = tensor

    def module(self, block_id: int, module: str) -> dict:
        return self.by_module.get(f"transformer_blocks.{block_id}.{module}.", {})

    def get(self, name: str):
        return self.by_name.get(name)


def progress(stage: str, **values) -> None:
    print(json.dumps({"event":"progress","stage":stage,**values},separators=(",",":")),file=sys.stderr,flush=True)


def snapshot() -> dict:
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {"allocated_bytes":int(torch.cuda.memory_allocated()),
            "reserved_bytes":int(torch.cuda.memory_reserved()),
            "free_bytes":int(free),"total_bytes":int(total)}


def index_block(reader, block_id: int, module: str, tensor_index=None) -> dict:
    prefix=f"transformer_blocks.{block_id}.{module}."
    if tensor_index is not None:
        found=dict(tensor_index.module(block_id, module))
    else:
        found={}
        for tensor in reader.tensors:
            name=str(tensor.name)
            if name.startswith(prefix):
                found[name[len(prefix):]]=tensor
    required=("to_q.weight","to_q.bias","to_k.weight","to_k.bias",
              "to_v.weight","to_v.bias","q_norm.weight","k_norm.weight",
              "to_out.0.weight","to_out.0.bias")
    missing=[name for name in required if name not in found]
    if missing:
        raise RuntimeError("missing_parameters:"+",".join(missing))
    gate_present=("to_gate_logits.weight" in found and "to_gate_logits.bias" in found)
    if ("to_gate_logits.weight" in found) != ("to_gate_logits.bias" in found):
        raise RuntimeError("incomplete_gate_parameters")
    found["_has_gate"]=gate_present
    return found


def cpu_values(tensor) -> torch.Tensor:
    raw=tensor.data
    if str(tensor.tensor_type.name)=="F32":
        array=np.asarray(raw)
    else:
        array=dequantize(raw,tensor.tensor_type)
    if int(array.size)!=int(tensor.n_elements):
        raise RuntimeError("invalid_tensor_payload:"+str(tensor.name))
    tensor_id = id(tensor)
    if tensor_id not in _VALIDATED_TENSOR_IDS:
        if not np.isfinite(array).all():
            raise RuntimeError("invalid_tensor_payload:"+str(tensor.name))
        _VALIDATED_TENSOR_IDS.add(tensor_id)
    shape=tuple(reversed([int(x) for x in tensor.shape]))
    array=np.asarray(array).reshape(shape)
    if not array.flags.writeable:
        array=np.array(array,copy=True)
    return torch.from_numpy(array)


def linear_from_gguf(x: torch.Tensor, tensors: dict, stem: str, device) -> torch.Tensor:
    wt=tensors[stem+".weight"]
    bt=tensors[stem+".bias"]
    weight_cpu=cpu_values(wt)
    expected=(int(x.shape[-1]),int(weight_cpu.shape[0]))
    if tuple(weight_cpu.shape)!=(expected[1],expected[0]):
        raise RuntimeError(f"weight_shape_mismatch:{stem}:{tuple(weight_cpu.shape)}:expected:{(expected[1],expected[0])}")
    bias_cpu=cpu_values(bt).reshape(-1)
    if int(bias_cpu.numel())!=int(weight_cpu.shape[0]):
        raise RuntimeError("bias_shape_mismatch:"+stem)
    weight_gpu=weight_cpu.to(device=device,dtype=x.dtype)
    bias_gpu=bias_cpu.to(device=device,dtype=x.dtype)
    del weight_cpu,bias_cpu
    y=F.linear(x,weight_gpu,bias_gpu)
    del weight_gpu,bias_gpu
    lora_store = getattr(tensors, "lora_store", None)
    lora_prefix = getattr(tensors, "lora_prefix", None)
    if lora_store is not None and lora_prefix is not None:
        target = "diffusion_model." + lora_prefix + stem
        y = lora_store.apply(x, y, target, tuple(int(v) for v in wt.shape)[::-1])
    return y


@torch.inference_mode()
def run(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    if args.tokens<=0 or args.context_tokens<=0:
        raise ValueError("token_counts_must_be_positive")
    if min(args.frames,args.latent_height,args.latent_width,args.temporal_scale,args.spatial_scale)<=0 or args.fps<=0:
        raise ValueError("positive_patch_geometry_scales_and_fps_required")
    if args.frames * args.latent_height * args.latent_width != args.tokens:
        raise ValueError("tokens_must_match_video_patch_geometry")
    path=Path(args.gguf)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    device=torch.device("cuda",torch.cuda.current_device())
    dtype=torch.float16
    torch.cuda.empty_cache()
    gc.collect()
    history_enabled=False
    history_error=None
    try:
        torch.cuda.memory._record_memory_history(enabled="all",context="all",stacks="all",max_entries=20000)
        history_enabled=True
    except Exception as exc:
        history_error=type(exc).__name__+":"+str(exc)[:120]
    cold_baseline=snapshot()
    progress("opening_gguf",block=args.block,tokens=args.tokens)
    reader=GGUFReader(str(path),"r")
    reset_cpu_values_validation_cache()
    module=args.module
    tensors=index_block(reader,args.block,module)
    has_gate=tensors.pop("_has_gate")
    progress("gguf_opened",module=module,parameter_count=len(tensors),gated_attention=has_gate)
    x=torch.randn((1,args.tokens,WIDTH),device=device,dtype=dtype)
    context=(x if module=="attn1" else
             torch.randn((1,args.context_tokens,WIDTH),device=device,dtype=dtype))
    # The first CUDA GEMM may initialize persistent backend workspace allocations.
    # Warm the exact GGUF projection before taking the release baseline so those
    # process-lifetime allocations are not misreported as leaked block weights.
    warmup=linear_from_gguf(x,tensors,"to_q",device)
    del warmup
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline=snapshot()
    torch.cuda.reset_peak_memory_stats()
    progress("cuda_gemm_warmup_complete",baseline_allocated_bytes=baseline["allocated_bytes"],baseline_reserved_bytes=baseline["reserved_bytes"])
    stages=[]
    peaks={"allocated_bytes":0,"reserved_bytes":0}
    def mark(stage):
        s=snapshot()
        stages.append({"stage":stage,**s})
        peaks["allocated_bytes"]=max(peaks["allocated_bytes"],s["allocated_bytes"])
        peaks["reserved_bytes"]=max(peaks["reserved_bytes"],s["reserved_bytes"])
        progress(stage,allocated_bytes=s["allocated_bytes"],reserved_bytes=s["reserved_bytes"],free_bytes=s["free_bytes"])
    mark("input_ready")

    q=linear_from_gguf(x,tensors,"to_q",device)
    k=linear_from_gguf(context,tensors,"to_k",device)
    v=linear_from_gguf(context,tensors,"to_v",device)
    qn=cpu_values(tensors["q_norm.weight"]).to(device=device,dtype=dtype)
    kn=cpu_values(tensors["k_norm.weight"]).to(device=device,dtype=dtype)
    q=F.rms_norm(q,(WIDTH,),weight=qn,eps=1e-5)
    k=F.rms_norm(k,(WIDTH,),weight=kn,eps=1e-5)
    del qn,kn
    mark("qkv_projected_and_normalized")

    q=q.view(1,args.tokens,HEADS,HEAD_DIM).transpose(1,2)
    kv_tokens=args.context_tokens if module=="attn2" else args.tokens
    k=k.view(1,kv_tokens,HEADS,HEAD_DIM).transpose(1,2)
    v=v.view(1,kv_tokens,HEADS,HEAD_DIM).transpose(1,2)
    if module=="attn1":
        position_grid=make_video_patch_position_grid(
            args.frames,args.latent_height,args.latent_width,fps=args.fps,device=device,
            scale_factors=(args.temporal_scale,args.spatial_scale,args.spatial_scale),
            causal_fix=True)
        rope_frequencies=video_split_rope_frequencies(
            position_grid,inner_dim=WIDTH,heads=HEADS,
            theta=10000.0,max_positions=(20.0,2048.0,2048.0),
            use_interval_midpoints=True,dtype=dtype)
        q=apply_video_split_rope(q,rope_frequencies)
        k=apply_video_split_rope(k,rope_frequencies)
        del position_grid,rope_frequencies
        mark("video_rope_complete")
    attended=F.scaled_dot_product_attention(q,k,v,dropout_p=0.0)
    attended=attended.transpose(1,2).contiguous().view(1,args.tokens,WIDTH)
    del q,k,v
    mark("scaled_dot_product_attention_complete")

    if has_gate:
        gate=linear_from_gguf(x,tensors,"to_gate_logits",device)
        attended=attended.view(1,args.tokens,HEADS,HEAD_DIM)*(2.0*torch.sigmoid(gate)).unsqueeze(-1)
        attended=attended.reshape(1,args.tokens,WIDTH)
        del gate
    mark("attention_output_ready")

    output=linear_from_gguf(attended,tensors,"to_out.0",device)
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError("non_finite_attention_output")
    checksum=float(output.float().sum().item())
    output_shape=list(output.shape)
    del output,attended,x,context,tensors,reader
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after=snapshot()
    allocator_diagnostic={"available":False,"history_enabled":history_enabled,"history_error":history_error}
    try:
        memory_snapshot=torch.cuda.memory._snapshot()
        active=[]
        for segment in memory_snapshot.get("segments",[]):
            for block in segment.get("blocks",[]):
                if block.get("state")=="active_allocated":
                    frames=block.get("frames",[]) or []
                    active.append({
                        "size_bytes":int(block.get("size",0)),
                        "frames":[str(frame.get("filename",""))+":"+str(frame.get("line",0)) for frame in frames[-4:]]
                    })
        active.sort(key=lambda item:item["size_bytes"],reverse=True)
        allocator_diagnostic={
            "available":True,
            "active_allocated_block_count":len(active),
            "active_allocated_bytes":sum(item["size_bytes"] for item in active),
            "history_enabled":history_enabled,"history_error":history_error,
            "largest_active_blocks":active[:12]
        }
    except Exception as diagnostic_error:
        allocator_diagnostic={"available":False,"error":type(diagnostic_error).__name__+":"+str(diagnostic_error)[:120]}
    peak_allocated=int(torch.cuda.max_memory_allocated())
    peak_reserved=int(torch.cuda.max_memory_reserved())
    released=after["allocated_bytes"]<=baseline["allocated_bytes"]+2*1024*1024
    return {"status":"ok" if released else "error",
            "test":"gguf_video_"+("self_attention" if module=="attn1" else "text_cross_attention"),
            "real_gguf_weights":True,"real_transformer_block_forward":False,
            "module":module,"gated_attention":has_gate,"rope_applied":module=="attn1",
            "rope_position_source":"latent_patch_grid" if module=="attn1" else None,
            "rope_config":{"type":"split","theta":10000.0,"max_positions":[20,2048,2048],
                           "midpoint_positions":True,"frequency_count":682,"identity_pad":2} if module=="attn1" else None,
            "position_geometry":[args.frames,args.latent_height,args.latent_width] if module=="attn1" else None,
            "fps":args.fps if module=="attn1" else None,
            "scale_factors":[args.temporal_scale,args.spatial_scale,args.spatial_scale] if module=="attn1" else None,
            "context_tokens":args.tokens if module=="attn1" else args.context_tokens,
            "omitted":["text_attention","AV_cross_attention","FFN","block_modulation"] if module=="attn1" else ["self_attention","RoPE","AV_cross_attention","FFN","block_modulation"],
            "block":args.block,"tokens":args.tokens,
            "dtype":str(dtype),"output_shape":output_shape,
            "cuda_device":torch.cuda.get_device_name(device),
            "cold_baseline":cold_baseline,"baseline":baseline,"peak_sampled":peaks,"peak_allocated_bytes":peak_allocated,
            "peak_reserved_bytes":peak_reserved,"stages":stages,
            "after_cleanup":after,"allocator_diagnostic":allocator_diagnostic,"allocations_released":released,
            "output_finite":True,"checksum":round(checksum,6),
            "elapsed_seconds":round(time.perf_counter()-args.started,3)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf",nargs="?",default=DEFAULT_GGUF)
    p.add_argument("--block",type=int,default=1)
    p.add_argument("--module",choices=MODULES,default="attn1")
    p.add_argument("--tokens",type=int,default=8)
    p.add_argument("--context-tokens",type=int,default=1024)
    p.add_argument("--frames",type=int,default=2)
    p.add_argument("--latent-height",type=int,default=2)
    p.add_argument("--latent-width",type=int,default=2)
    p.add_argument("--fps",type=float,default=24.0)
    p.add_argument("--temporal-scale",type=int,default=8)
    p.add_argument("--spatial-scale",type=int,default=32)
    a=p.parse_args()
    a.started=time.perf_counter()
    try:
        result=run(a)
        print(json.dumps(result,separators=(",",":")))
        if result["status"]!="ok":
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        print(json.dumps({"status":"error","test":"gguf_video_attention_projection_sdpa",
                          "error_type":type(exc).__name__,"error":str(exc)[:220]},separators=(",",":")))
        raise SystemExit(1)


if __name__=="__main__":
    main()
