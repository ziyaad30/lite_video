"""Persistent cache for final LTX-2.3 prompt conditioning tensors only."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache" / "prompt_conditioning"
CACHE_VERSION = 1
CONTEXT_SHAPE = (1, 1024, 6144)
MASK_SHAPE = (1, 1024)


def _file_identity(value):
    path = Path(value).expanduser().resolve()
    stat = path.stat()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return {
        "path": str(path).lower(),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def cache_key(prompt, gemma_path, projection_path, gguf_path, gpu_layers):
    source_files = (
        ROOT / "conditioning" / "conditioning_v23.py",
        ROOT / "conditioning" / "embeddings_connector.py",
    )
    source_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files
    }
    identity = {
        "version": CACHE_VERSION,
        "prompt": prompt,
        "gemma": _file_identity(gemma_path),
        "projection": _file_identity(projection_path),
        "connector_gguf": _file_identity(gguf_path),
        "gpu_layers": int(gpu_layers),
        "conditioning_source_sha256": source_hashes,
    }
    payload = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(key):
    return CACHE_DIR / "prepared_conditioning.pt"


def load_conditioning(key):
    path = _cache_path(key)
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(payload, dict) or payload.get("version") != CACHE_VERSION
                or payload.get("key") != key):
            return None
        context = payload.get("context")
        mask = payload.get("attention_mask")
        if (not isinstance(context, torch.Tensor)
                or not isinstance(mask, torch.Tensor)
                or tuple(context.shape) != CONTEXT_SHAPE
                or tuple(mask.shape) != MASK_SHAPE
                or context.dtype != torch.float32
                or mask.dtype != torch.bool
                or not bool(torch.isfinite(context).all().item())
                or not bool(mask.all().item())):
            return None
        os.utime(path, None)
        return context.contiguous().numpy(), mask.contiguous().numpy()
    except Exception:
        return None


def save_conditioning(key, context_array, mask_array):
    context = torch.as_tensor(np.asarray(context_array), dtype=torch.float32, device="cpu").contiguous()
    mask = torch.as_tensor(np.asarray(mask_array), dtype=torch.bool, device="cpu").contiguous()
    if (tuple(context.shape) != CONTEXT_SHAPE or tuple(mask.shape) != MASK_SHAPE
            or not bool(torch.isfinite(context).all().item()) or not bool(mask.all().item())):
        raise ValueError("refusing_to_cache_invalid_final_conditioning")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    destination = _cache_path(key)
    fd, temporary_name = tempfile.mkstemp(prefix=key + ".", suffix=".tmp", dir=CACHE_DIR)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        torch.save({
            "version": CACHE_VERSION,
            "key": key,
            "context": context,
            "attention_mask": mask,
        }, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
