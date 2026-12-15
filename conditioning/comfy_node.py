"""ComfyUI text-conditioning node for the Sulphur 2 pipeline.

Model files are selected by the user and discovered through ComfyUI's
registered model directories. Gemma/llama.cpp runs in a spawned process.
"""
from __future__ import annotations

import io
import json
import multiprocessing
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


def _conditioning_worker(connection, prompt: str, gemma_path: str,
                         projection_path: str, gguf_path: str,
                         gpu_layers: int) -> None:
    """Run the heavyweight Gemma/connector stage in an isolated process."""
    try:
        import torch
        from .conditioning_v23 import encode_prompt_v23

        result = encode_prompt_v23(
            prompt=prompt,
            gemma_path=gemma_path,
            projection_path=projection_path,
            gguf_path=gguf_path,
            gpu_layers=gpu_layers,
        )
        cpu_result = []
        for tensor, metadata in result:
            cpu_tensor = tensor.detach().to(device="cpu").contiguous()
            cpu_metadata = {
                key: (value.detach().to(device="cpu").contiguous()
                      if isinstance(value, torch.Tensor) else value)
                for key, value in metadata.items()
            }
            cpu_result.append([cpu_tensor, cpu_metadata])

        buffer = io.BytesIO()
        torch.save(cpu_result, buffer)
        connection.send_bytes(b"OK\0" + buffer.getvalue())
    except BaseException as exc:
        message = json.dumps({
            "error": type(exc).__name__,
            "message": str(exc)[:500],
        }).encode("utf-8")
        try:
            connection.send_bytes(b"ERR\0" + message)
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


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
        gemma_models = _list_models("text_encoders", "text_encoders", (".gguf",))
        connector_models = _list_models(
            "text_encoders", "clip", ("_embeddings_connectors.safetensors",)
        )
        sulphur_models = _list_models(
            "diffusion_models", "diffusion_models", (".gguf",)
        )
        return {
            "required": {
                "gemma_model": (gemma_models or ["<no GGUF models found in models/text_encoders>"],),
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
                _resolve_model("text_encoders", "text_encoders", gemma_model, (".gguf",)),
                _resolve_model(
                    "text_encoders", "clip", connector_projection,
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

        gemma_path = _resolve_model(
            "text_encoders", "text_encoders", gemma_model, (".gguf",)
        )
        projection_path = _resolve_model(
            "text_encoders", "clip", connector_projection,
            ("_embeddings_connectors.safetensors",),
        )
        gguf_path = _resolve_model(
            "diffusion_models", "diffusion_models", sulphur2_model, (".gguf",)
        )

        context = multiprocessing.get_context("spawn")
        receive_conn, send_conn = context.Pipe(duplex=False)
        process = context.Process(
            target=_conditioning_worker,
            args=(
                send_conn,
                prompt,
                str(gemma_path),
                str(projection_path),
                str(gguf_path),
                int(settings.GEMMA_N_GPU_LAYERS),
            ),
            name="Sulphur2-Gemma-Conditioning",
        )
        process.start()
        send_conn.close()
        try:
            payload = receive_conn.recv_bytes()
        except EOFError as exc:
            process.join()
            raise RuntimeError(
                f"Conditioning worker exited without a result (exit code {process.exitcode})."
            ) from exc
        finally:
            receive_conn.close()
            process.join()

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
            "gemma_process_exitcode": process.exitcode,
            "conditioning_device": "cpu",
        }, separators=(",", ":"))
        return (conditioning, diagnostics)


NODE_CLASS_MAPPINGS = {
    "Sulphur2TextConditioning": Sulphur2TextConditioning,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Sulphur2TextConditioning": "Sulphur 2 Text Conditioning",
}
