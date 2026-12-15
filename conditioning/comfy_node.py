"""ComfyUI text-conditioning node for the Sulphur 2 pipeline.

Model files are selected by the user and discovered through ComfyUI's
registered model directories. Gemma/llama.cpp runs in a standalone Python subprocess.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import os
from pathlib import Path

import folder_paths

from ..management import settings


def _model_roots(folder_type: str, required_directory: str) -> list[Path]:
    roots = []
    for raw_root in folder_paths.get_folder_paths(folder_type):
        root = Path(raw_root)
        if root.name.lower() == required_directory.lower() and root.is_dir():
            roots.append(root)
    return roots


def _list_models(folder_type: str, required_directory: str,
                 extensions: tuple[str, ...]) -> list[str]:
    choices = set()
    for root in _model_roots(folder_type, required_directory):
        for current, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for filename in files:
                if filename.lower().endswith(extensions):
                    choices.add((Path(current) / filename).relative_to(root).as_posix())
    return sorted(choices, key=str.casefold)


def _resolve_model(folder_type: str, required_directory: str,
                   selection: str, extensions: tuple[str, ...]) -> Path:
    if not selection or selection.startswith("<"):
        raise FileNotFoundError(
            f"No {required_directory} model selected. Place the model in ComfyUI/models/{required_directory}/ and refresh the node list."
        )
    relative = Path(selection)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Model selection must be a relative path inside its ComfyUI model directory.")
    for root in _model_roots(folder_type, required_directory):
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            continue
        if candidate.is_file() and candidate.name.lower().endswith(extensions):
            return candidate
    raise FileNotFoundError(
        f"Selected model was not found in ComfyUI/models/{required_directory}/: {selection}"
    )


def _resolve_gemma(selection: str) -> Path:
    """Use the exact configured Gemma GGUF path; never query ComfyUI folder categories."""
    path = Path(settings.GEMMA_GGUF).resolve()
    if selection != path.name:
        raise ValueError(f"Select the configured Gemma model: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Gemma GGUF not found at configured path: {path}")
    return path

def _asset_signature(path: Path) -> tuple:
    try:
        stat = path.stat()
        return (str(path), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return (str(path), None, None)


class Sulphur2TextConditioning:
    """Encode a prompt into AV conditioning for the Sulphur 2 pipeline."""

    @classmethod
    def INPUT_TYPES(cls):
        gemma_models = [Path(settings.GEMMA_GGUF).name] if Path(settings.GEMMA_GGUF).is_file() else []
        connector_models = _list_models(
            "clip", "clip", ("_embeddings_connectors.safetensors",)
        )
        sulphur_models = _list_models(
            "diffusion_models", "diffusion_models", (".gguf",)
        )
        return {
            "required": {
                "gemma_model": (gemma_models or ["<no GGUF models found in models/clip>"],),
                "connector_projection": (
                    connector_models or ["<no connector projection found in models/clip>"],
                ),
                "sulphur2_model": (
                    sulphur_models or ["<no GGUF models found in models/diffusion_models>"],
                ),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "dynamicPrompts": False,
                }),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "diagnostics")
    FUNCTION = "encode"
    CATEGORY = "Sulphur 2/conditioning"

    @classmethod
    def IS_CHANGED(cls, gemma_model, connector_projection, sulphur2_model, prompt):
        del prompt
        try:
            selected = (
                _resolve_gemma(gemma_model),
                _resolve_model(
                    "clip", "clip", connector_projection,
                    ("_embeddings_connectors.safetensors",),
                ),
                _resolve_model(
                    "diffusion_models", "diffusion_models", sulphur2_model, (".gguf",)
                ),
            )
            return tuple(_asset_signature(path) for path in selected)
        except (FileNotFoundError, ValueError):
            return float("nan")

    def encode(self, gemma_model: str, connector_projection: str,
               sulphur2_model: str, prompt: str):
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("Enter a text prompt.")

        gemma_path = _resolve_gemma(gemma_model)
        projection_path = _resolve_model(
            "clip", "clip", connector_projection,
            ("_embeddings_connectors.safetensors",),
        )
        gguf_path = _resolve_model(
            "diffusion_models", "diffusion_models", sulphur2_model, (".gguf",)
        )

        worker_script = Path(__file__).with_name("worker.py")
        request = json.dumps({
            "prompt": prompt, "gemma_path": str(gemma_path),
            "projection_path": str(projection_path), "gguf_path": str(gguf_path),
            "gpu_layers": int(settings.GEMMA_N_GPU_LAYERS),
        }).encode("utf-8")
        completed = subprocess.run(
            [sys.executable, str(worker_script)], input=request,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=str(worker_script.parents[1]), check=False,
        )
        payload = completed.stdout
        if not payload:
            detail = completed.stderr.decode("utf-8", errors="replace")[-500:]
            raise RuntimeError(
                f"Conditioning subprocess returned no result "
                f"(exit code {completed.returncode}): {detail}"
            )

        if payload.startswith(b"ERR\0"):
            error = json.loads(payload[4:].decode("utf-8"))
            raise RuntimeError(f"{error['error']}: {error['message']}")
        if not payload.startswith(b"OK\0"):
            raise RuntimeError("Conditioning worker returned an invalid response.")

        import torch
        conditioning = torch.load(
            io.BytesIO(payload[3:]),
            map_location="cpu",
            weights_only=False,
        )
        tensor = conditioning[0][0]
        diagnostics = json.dumps({
            "status": "ok",
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "finite": bool(torch.isfinite(tensor).all().item()),
            "gemma_process_exitcode": completed.returncode,
            "conditioning_device": "cpu",
        }, separators=(",", ":"))
        return (conditioning, diagnostics)


NODE_CLASS_MAPPINGS = {
    "Sulphur2TextConditioning": Sulphur2TextConditioning,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Sulphur2TextConditioning": "Sulphur 2 Text Conditioning",
}
