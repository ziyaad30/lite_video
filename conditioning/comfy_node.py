"""ComfyUI text-conditioning node for the Sulphur 2 pipeline.

Gemma runs in a short-lived spawned process so llama.cpp and its model are
fully released when conditioning finishes. Only CPU conditioning tensors
cross back into the ComfyUI process.
"""
from __future__ import annotations

import io
import json
import multiprocessing
from pathlib import Path

from ..management import settings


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
    """Encode a prompt into the AV conditioning expected by Sulphur 2."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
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
    def IS_CHANGED(cls, **kwargs):
        # ComfyUI still owns prompt caching. Include configured asset versions
        # so replacing a model invalidates this node without coupling it to
        # downstream sampler settings.
        assets = (
            settings.GEMMA_GGUF,
            settings.CONNECTOR_PROJECTION,
            settings.LTX_GGUF,
        )
        return tuple(_asset_signature(Path(path)) for path in assets)

    def encode(self, prompt: str):
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("Enter a text prompt.")

        paths = (
            settings.GEMMA_GGUF,
            settings.CONNECTOR_PROJECTION,
            settings.LTX_GGUF,
        )
        missing = [str(path) for path in paths if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError("Required conditioning asset not found: " + missing[0])

        context = multiprocessing.get_context("spawn")
        receive_conn, send_conn = context.Pipe(duplex=False)
        process = context.Process(
            target=_conditioning_worker,
            args=(
                send_conn,
                prompt,
                str(settings.GEMMA_GGUF),
                str(settings.CONNECTOR_PROJECTION),
                str(settings.LTX_GGUF),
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
            if process.is_alive():
                process.join()
            else:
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
