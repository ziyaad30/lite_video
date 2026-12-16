"""ComfyUI adapter for the streamed Sulphur 2 paired AV sampler."""
from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
from pathlib import Path

import torch

from ..management import settings
from ..pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig
from .comfy_node import _list_models, _resolve_model


def _trim_sampler_start_working_set() -> dict:
    """Collect unreachable Python objects and ask Windows to trim this process once."""
    gc.collect()
    if os.name != "nt":
        return {"supported": False, "trimmed": False}
    try:
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
        psapi.EmptyWorkingSet.restype = wintypes.BOOL
        if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"supported": True, "trimmed": True}
    except Exception as exc:
        # Memory trimming is best-effort; it must never prevent a valid generation.
        return {"supported": True, "trimmed": False, "error": type(exc).__name__}


class CustomSulphur2Sampler:
    @classmethod
    def INPUT_TYPES(cls):
        models = _list_models("diffusion_models", "diffusion_models", (".gguf",))
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "video_latent": ("LATENT",),
                "audio_latent": ("LATENT",),
                "sulphur2_model": (models or ["<no GGUF models found in models/diffusion_models>"],),
                "steps": ("INT", {"default": 4, "min": 1}),
                "seed": ("INT", {"default": 874085480483534, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 120.0}),
                "safety_free_mib": ("INT", {"default": 512, "min": 0, "max": 16384}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("video_latent", "audio_latent", "diagnostics")
    FUNCTION = "sample"
    CATEGORY = "Sulphur 2/sampling"

    @classmethod
    def IS_CHANGED(cls, conditioning, video_latent, audio_latent, sulphur2_model,
                   steps, seed, frame_rate, safety_free_mib, unique_id=None):
        del conditioning, video_latent, audio_latent, steps, seed, frame_rate, safety_free_mib, unique_id
        try:
            path = _resolve_model("diffusion_models", "diffusion_models", sulphur2_model, (".gguf",))
            stat = path.stat()
            return (str(path), stat.st_size, stat.st_mtime_ns)
        except (OSError, ValueError):
            return float("nan")

    def sample(self, conditioning, video_latent, audio_latent, sulphur2_model,
               steps, seed, frame_rate, safety_free_mib, unique_id):
        # Conditioning has completed upstream; trim once before sampler setup/block execution.\n        working_set_trim = _trim_sampler_start_working_set()\n        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise ValueError("conditioning_input_is_empty")
        item = conditioning[0]
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError("conditioning_entry_must_contain_tensor_and_metadata")
        context = item[0]
        metadata = item[1]
        if not torch.is_tensor(context):
            raise TypeError("conditioning_context_must_be_a_tensor")
        context = context.detach().to(device="cpu", dtype=torch.float32).contiguous()
        mask = metadata.get("attention_mask")
        if mask is None:
            mask = torch.ones(context.shape[:2], dtype=torch.bool)
        else:
            mask = torch.as_tensor(mask).detach().to(device="cpu", dtype=torch.bool).contiguous()
        if tuple(context.shape) != (1, 1024, 6144) or tuple(mask.shape) != (1, 1024):
            raise ValueError("conditioning_must_be_1x1024x6144_with_1x1024_mask")
        if not bool(torch.isfinite(context).all().item()) or not bool(mask.all().item()):
            raise ValueError("conditioning_must_be_finite_with_valid_mask")

        if not isinstance(video_latent, dict) or "samples" not in video_latent:
            raise ValueError("video_latent_must_contain_samples")
        if not isinstance(audio_latent, dict) or "samples" not in audio_latent:
            raise ValueError("audio_latent_must_contain_samples")
        video_samples = video_latent["samples"]
        audio_samples = audio_latent["samples"]
        if not torch.is_tensor(video_samples) or not torch.is_tensor(audio_samples):
            raise TypeError("video_and_audio_samples_must_be_tensors")

        noise_mask = video_latent.get("noise_mask")
        if noise_mask is not None:
            noise_mask = torch.as_tensor(noise_mask).detach().to(device="cpu", dtype=torch.float32).contiguous()

        model_path = _resolve_model(
            "diffusion_models", "diffusion_models", sulphur2_model, (".gguf",)
        )
        config = T2VPipelineConfig(
            transformer=Path(model_path),
            num_inference_steps=int(steps),
            seed=int(seed),
            frame_rate=float(frame_rate),
            safety_free_mib=int(safety_free_mib),
        )
        pipeline = T2VPipeline(config)
        progress = None
        try:
            import comfy.utils
            progress = comfy.utils.ProgressBar(1, node_id=str(unique_id))
        except (ImportError, AttributeError, TypeError):
            progress = None

        def check_interrupted():
            try:
                import comfy.model_management
                comfy.model_management.throw_exception_if_processing_interrupted()
            except ImportError:
                return False
            except Exception as exc:
                if type(exc).__name__ == "InterruptProcessingException":
                    return True
                raise
            return False

        first_progress_elapsed = None

        def report_progress(event):
            nonlocal first_progress_elapsed
            if not isinstance(event, dict) or event.get("event") != "block_progress":
                return
            total_pairs = int(event.get("total_pairs", 0))
            completed_pairs = int(event.get("completed_pairs", 0))
            elapsed = float(event.get("elapsed_seconds", 0.0))
            if progress is not None and total_pairs > 0:
                progress.update_absolute(
                    completed_pairs,
                    total=total_pairs,
                )

            # Estimate from measured block execution time only; exclude model
            # loading and setup before the first completed block.
            if completed_pairs == 1:
                first_progress_elapsed = elapsed
                eta_seconds = None
            elif completed_pairs > 1 and first_progress_elapsed is not None:
                measured = max(0.0, elapsed - first_progress_elapsed)
                average_pair_seconds = measured / (completed_pairs - 1)
                eta_seconds = round(average_pair_seconds * max(0, total_pairs - completed_pairs))
            else:
                eta_seconds = None

            console_event = {
                "event": "sulphur2_sampler_progress",
                "completed": completed_pairs,
                "total": total_pairs,
                "percent": round(100.0 * completed_pairs / total_pairs, 1) if total_pairs else 0.0,
                "step": int(event.get("step", 0)),
                "steps": int(event.get("steps", 0)),
                "block": event.get("last_block"),
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": eta_seconds,
            }
            logging.getLogger(__name__).info(
                "%s", json.dumps(console_event, separators=(",", ":"))
            )

        try:
            result = pipeline(
                "", output_type="pt", return_latents=True, decode_output=False,
                progress_callback=report_progress,
                cancel_callback=check_interrupted,
                conditioning_data=(context.numpy(), mask.numpy()),
                video_latent=video_samples.detach().to(device="cpu").contiguous(),
                audio_latent=audio_samples.detach().to(device="cpu").contiguous(),
                video_noise_mask=noise_mask,
            )
        except Exception as exc:
            if type(exc).__name__ == "PipelineCancelledError":
                try:
                    import comfy.model_management
                    comfy.model_management.throw_exception_if_processing_interrupted()
                except ImportError:
                    pass
            raise
        latents = result.get("latents")
        if not isinstance(latents, dict) or "video" not in latents or "audio" not in latents:
            raise RuntimeError("sampler_did_not_return_both_latent_streams")

        video_out = dict(video_latent)
        audio_out = dict(audio_latent)
        video_out["samples"] = latents["video"]
        audio_out["samples"] = latents["audio"]
        diagnostics = {
            "status": "ok",
            "sampler": "Custom Sulphur 2 Sampler",
            "working_set_trim_before_sampling": working_set_trim,\n            "steps": int(steps),
            "seed": int(seed),
            "mode": "i2v" if noise_mask is not None else "t2v",
            "video_shape": list(latents["video"].shape),
            "audio_shape": list(latents["audio"].shape),
            "video_noise_mask_preserved": noise_mask is not None,
            "finite": bool(torch.isfinite(latents["video"]).all().item()
                           and torch.isfinite(latents["audio"]).all().item()),
            "block_step_pairs_completed": result.get("block_step_pairs_completed"),
            "block_step_pairs_total": result.get("block_step_pairs_total"),
        }
        return (video_out, audio_out, json.dumps(diagnostics, separators=(",", ":")))


NODE_CLASS_MAPPINGS = {"CustomSulphur2Sampler": CustomSulphur2Sampler}
NODE_DISPLAY_NAME_MAPPINGS = {"CustomSulphur2Sampler": "Custom Sulphur 2 Sampler"}
