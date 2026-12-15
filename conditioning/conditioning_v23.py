"""LTX-2.3 V2 Gemma -> aggregate projection -> AV connector conditioning.

This module is beta-only. It does not import the V1 Gemma encoder or its
19B projection/connector path. The projection tensors come from the 2.3
safetensors checkpoint; the two 8-layer connectors and 128 learned registers
come from the 2.3 GGUF.
"""
from __future__ import annotations

import ctypes
import gc
import html
import math
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, dequantize
try:
    from ..management.settings import GEMMA_N_BATCH, GEMMA_N_CTX
except ImportError:
    from management.settings import GEMMA_N_BATCH, GEMMA_N_CTX
from llama_cpp import Llama, llama_cpp as binding
from safetensors import safe_open

try:
    import ftfy
except ImportError:
    ftfy = None


def basic_clean(text: str) -> str:
    text = str(text)
    if ftfy is not None:
        text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text: str) -> str:
    return re.sub(r"\\s+", " ", text).strip()


def prompt_clean(text: str) -> str:
    return whitespace_clean(basic_clean(text))


GEMMA_LAYERS = 49
GEMMA_WIDTH = 3840
FEATURE_WIDTH = GEMMA_LAYERS * GEMMA_WIDTH
MODALITIES = {
    "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
    "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
}


def _trim_process_working_set() -> bool:
    """Ask Windows to evict unused pageable pages from this process working set."""
    if os.name != "nt":
        return False
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL
    if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    return True


def _trim_connector_block(block_index: int, blocks_total: int = 8) -> bool:
    """Trim the process working set every seven blocks and at the final boundary."""
    if (block_index + 1) % 7 != 0 and block_index + 1 != blocks_total:
        return False
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return _trim_process_working_set()


def _capture_gemma_features(prompt: str, gemma_path: str, gpu_layers: int) -> torch.Tensor:
    prompt = prompt_clean(prompt)
    if not prompt:
        raise ValueError("Enter a prompt first.")
    if not Path(gemma_path).expanduser().is_file():
        raise FileNotFoundError(f"Gemma GGUF not found: {gemma_path}")
    if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
        raise RuntimeError("Installed llama_cpp is missing llama_get_gemma3_layer_outputs")
    n_ctx = max(512, int(GEMMA_N_CTX))
    # Capture API exposes only the most recent llama_decode batch. Keep
    # llama.cpp's known-good 256-token batch size and explicitly capture each
    # chunk; increasing n_batch to n_ctx can yield an empty (49, 0, 0) capture
    # with the installed Gemma3 llama.cpp build.
    n_batch = max(1, int(GEMMA_N_BATCH))
    llm = Llama(
        model_path=str(Path(gemma_path).expanduser()),
        n_gpu_layers=int(gpu_layers),
        n_ctx=n_ctx,
        n_batch=n_batch,
        logits_all=True,
        use_mmap=True,
        verbose=False,
    )
    try:
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        if not tokens:
            raise RuntimeError("Gemma tokenizer returned no tokens")
        if len(tokens) > n_ctx:
            raise ValueError(
                f"Gemma prompt has {len(tokens)} tokens but GEMMA_N_CTX is "
                f"{n_ctx}; increase GEMMA_N_CTX in management/settings.py."
            )
        llm.reset()
        captured_chunks = []
        for start in range(0, len(tokens), n_batch):
            chunk = tokens[start:start + n_batch]
            llm.eval(chunk)
            n_layers = ctypes.c_int32()
            n_tokens = ctypes.c_int32()
            n_embd = ctypes.c_int32()
            ptr = binding.llama_get_gemma3_layer_outputs(
                llm._ctx.ctx,
                ctypes.byref(n_layers),
                ctypes.byref(n_tokens),
                ctypes.byref(n_embd),
            )
            actual = (n_layers.value, n_tokens.value, n_embd.value)
            expected = (GEMMA_LAYERS, len(chunk), GEMMA_WIDTH)
            if not ptr or actual != expected:
                raise RuntimeError(
                    f"Gemma layer capture chunk {start // n_batch + 1} "
                    f"shape {actual}; expected {expected}"
                )
            raw = np.ctypeslib.as_array(
                ptr, shape=(n_layers.value * n_tokens.value * n_embd.value,)
            )
            chunk_states = raw.reshape(
                n_tokens.value, n_layers.value, n_embd.value
            ).copy()
            del raw
            if not np.isfinite(chunk_states).all():
                raise RuntimeError("Gemma capture contains NaN or Inf")
            captured_chunks.append(chunk_states)
        states = np.concatenate(captured_chunks, axis=0)
        del captured_chunks
        native_states = torch.from_numpy(states).to(dtype=torch.bfloat16)
        del states
        hidden = native_states.permute(0, 2, 1).unsqueeze(0).contiguous()
        del native_states
        variance = torch.mean(hidden.square(), dim=2, keepdim=True)
        normalized = hidden * torch.rsqrt(variance + 1e-6)
        features = normalized.reshape(1, len(tokens), FEATURE_WIDTH).contiguous()
        del hidden, variance, normalized
        if not torch.isfinite(features).all():
            raise RuntimeError("V2 Gemma feature preparation produced NaN or Inf")
        return features
    finally:
        llm.close()
        del llm
        gc.collect()


def _connector_tensor_map(reader):
    return {str(t.name): t for t in reader.tensors}


def _load_connector_block(reader, tensor_map, runtime_module, cfg, block_index):
    """Decode and return exactly one CPU connector block."""
    block = runtime_module._TransformerBlock1D(
        cfg["width"],
        cfg["heads"],
        cfg["head_dim"],
        apply_gated_attention=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    loaded = 0
    for runtime_name, parameter in block.state_dict().items():
        gguf_name = (
            f"{cfg['prefix']}.transformer_1d_blocks."
            f"{block_index}.{runtime_name}"
        )
        tensor = tensor_map.get(gguf_name)
        if tensor is None:
            raise KeyError(f"Missing LTX-2.3 connector tensor: {gguf_name}")
        elements = int(tensor.n_elements)
        if elements * 4 > 320 * 1024 * 1024:
            raise MemoryError(f"Connector tensor exceeds 320 MiB decode limit: {gguf_name}")
        expected_shape = (
            tuple(reversed([int(v) for v in tensor.shape]))
            if parameter.ndim == 2
            else tuple(int(v) for v in tensor.shape)
        )
        if tuple(parameter.shape) != expected_shape:
            raise ValueError(f"Connector shape mismatch: {gguf_name}")
        decoded = dequantize(tensor.data, tensor.tensor_type)
        if int(decoded.size) != elements or not np.isfinite(decoded).all():
            raise ValueError(f"Invalid connector tensor payload: {gguf_name}")
        values = np.array(decoded, copy=True).reshape(expected_shape)
        with torch.no_grad():
            parameter.copy_(torch.from_numpy(values).to(dtype=parameter.dtype))
        del decoded, values
        loaded += 1
    if loaded != 16:
        raise RuntimeError(
            f"Connector block {block_index} loaded {loaded}/16 parameters"
        )
    return block


def _load_connector_registers(reader, tensor_map, connector, cfg):
    name = f"{cfg['prefix']}.learnable_registers"
    tensor = tensor_map.get(name)
    if tensor is None:
        raise KeyError(f"Missing learned connector registers: {name}")
    shape = tuple(reversed([int(v) for v in tensor.shape]))
    expected = (128, cfg["width"])
    if shape != expected:
        raise ValueError(f"Register shape mismatch: {shape}")
    decoded = dequantize(tensor.data, tensor.tensor_type)
    if int(decoded.size) != 128 * cfg["width"] or not np.isfinite(decoded).all():
        raise ValueError(f"Invalid register payload: {name}")
    values = np.array(decoded, copy=True).reshape(shape)
    with torch.no_grad():
        connector.learnable_registers.copy_(torch.from_numpy(values))
    del decoded, values
    if not bool(torch.isfinite(connector.learnable_registers).all().item()):
        raise RuntimeError("Connector registers contain non-finite values")


def _aggregate_projection_cuda(sf, prefix: str, features: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Execute the BF16 aggregate projection on CUDA in bounded FP32 chunks.

    SM75 GPUs lack native BF16 tensor cores. Promote small BF16 checkpoint
    slices to FP32 on CUDA rather than executing the projection on CPU or
    allocating the full 1.5-GB video matrix on a 4-GB GPU.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LTX-2.3 text conditioning; CPU fallback is disabled.")
    device = torch.device("cuda")
    weight_slice = sf.get_slice(prefix + ".weight")
    shape = tuple(int(v) for v in weight_slice.get_shape())
    if shape != (cfg["width"], FEATURE_WIDTH):
        raise ValueError(f"{prefix} weight shape mismatch: {shape}")
    bias = sf.get_tensor(prefix + ".bias")
    if tuple(bias.shape) != (cfg["width"],) or bias.dtype != torch.bfloat16:
        raise ValueError(f"{prefix} bias shape/dtype mismatch")
    if weight_slice[0:1, 0:1].dtype != torch.bfloat16:
        raise TypeError(f"{prefix} weight must be BF16")
    x = features.to(device=device, dtype=torch.float32)
    x = x * math.sqrt(cfg["width"] / GEMMA_WIDTH)
    output = torch.zeros((x.shape[0], x.shape[1], cfg["width"]), device=device, dtype=torch.float32)
    chunk_width = 4096
    with torch.inference_mode():
        for start in range(0, FEATURE_WIDTH, chunk_width):
            stop = min(FEATURE_WIDTH, start + chunk_width)
            weight = weight_slice[:, start:stop].to(device=device, dtype=torch.float32)
            output.add_(F.linear(x[..., start:stop], weight))
            del weight
        output.add_(bias.to(device=device, dtype=torch.float32))
    del x, bias
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError(f"{prefix} CUDA projection returned NaN or Inf")
    return output


def encode_prompt_v23(
    prompt: str,
    gemma_path: str,
    projection_path: str,
    gguf_path: str,
    gpu_layers: int = 15,
    gguf_reader=None,
) -> list:
    """Return sampler conditioning with CUDA-resident LTX-2.3 AV context."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LTX-2.3 conditioning; CPU fallback is disabled.")
    if not Path(projection_path).expanduser().is_file():
        raise FileNotFoundError(f"LTX-2.3 projection checkpoint not found: {projection_path}")
    if not Path(gguf_path).expanduser().is_file():
        raise FileNotFoundError(f"LTX-2.3 GGUF not found: {gguf_path}")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    features = _capture_gemma_features(prompt, gemma_path, gpu_layers)
    reader = gguf_reader if gguf_reader is not None else GGUFReader(str(Path(gguf_path).expanduser()), mode="r")
    runtime_path = Path(__file__).with_name("embeddings_connector.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("_ltx23_beta_embeddings_connector", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import the isolated LTX-2.3 connector implementation")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    outputs = {}
    tensor_map = _connector_tensor_map(reader)
    with safe_open(str(Path(projection_path).expanduser()), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        if metadata.get("model_version") != "2.3.0":
            raise ValueError("Aggregate projection checkpoint model_version must be 2.3.0")
        for modality, cfg in MODALITIES.items():
            prefix = f"text_embedding_projection.{modality}_aggregate_embed"
            projected = _aggregate_projection_cuda(sf, prefix, features, cfg)
            connector = runtime_module.StandaloneEmbeddings1DConnector(
                attention_head_dim=cfg["head_dim"],
                num_attention_heads=cfg["heads"],
                num_layers=0,
                positional_embedding_max_pos=(4096,),
                num_learnable_registers=128,
                apply_gated_attention=True,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
            _load_connector_registers(reader, tensor_map, connector, cfg)
            def block_loader(block_index):
                return _load_connector_block(
                    reader, tensor_map, runtime_module, cfg, block_index
                )
            with torch.inference_mode():
                conditioned, returned_mask = connector.forward_streaming(
                    projected,
                    block_loader,
                    None,
                    execution_device=torch.device("cuda"),
                    num_layers=8,
                    after_block=_trim_connector_block,
                )
            expected_tokens = math.ceil(max(1024, features.shape[1]) / 128) * 128
            if returned_mask is not None or tuple(conditioned.shape) != (1, expected_tokens, cfg["width"]):
                raise RuntimeError(f"{modality} connector output shape/mask is invalid")
            if conditioned.device.type != "cuda" or not bool(torch.isfinite(conditioned).all().item()):
                raise RuntimeError(f"{modality} connector output is not finite CUDA data")
            print(
                f"[LTX-2.3 BETA] {modality} connector execution=CUDA "
                f"weights=one-block-at-a-time dtype={conditioned.dtype} "
                f"shape={tuple(conditioned.shape)}"
            )
            outputs[modality] = conditioned.contiguous()
            del projected, connector, conditioned, block_loader
            torch.cuda.empty_cache()
            gc.collect()

    del features, reader
    gc.collect()
    context = torch.cat((outputs["video"], outputs["audio"]), dim=-1)
    del outputs
    if context.device.type != "cuda" or tuple(context.shape[-1:]) != (6144,) or not bool(torch.isfinite(context).all().item()):
        raise RuntimeError(f"Invalid LTX-2.3 CUDA AV context: {tuple(context.shape)} on {context.device}")
    mask = torch.ones(context.shape[:2], dtype=torch.bool, device=context.device)
    return [[context, {"attention_mask": mask}]]
