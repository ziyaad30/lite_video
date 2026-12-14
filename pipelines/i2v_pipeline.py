"""Reusable, engine-independent LTX-2.3 image-to-video pipeline API."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from management.settings import (
    LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE,
)
from pipelines.runtime.generation import DEFAULT_BLOCKS
from pipelines.runtime.i2v_core import run as _run
from pipelines.runtime.session import GPU_EXECUTION_LOCK, PipelineCancelledError


class _ProgressCapture(io.StringIO):
    """Parse compact JSON progress events emitted by the internal runtime."""
    def __init__(self, callback, cancel_callback=None):
        super().__init__()
        self.callback = callback
        self.cancel_callback = cancel_callback
        self.pending = ""
        self.last_console_percent = None

    def write(self, value):
        self.pending += value
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            try:
                event = json.loads(line)
            except (ValueError, TypeError):
                sys.__stderr__.write(line + "\n")
                sys.__stderr__.flush()
                continue
            if not isinstance(event, dict):
                continue
            if self.callback:
                self.callback(event)
            event_type = event.get("event")
            if event_type in ("progress", "block_progress"):
                try:
                    total = max(1, int(event.get("total_pairs", 1)))
                    completed = min(total, max(0, int(event.get("completed_pairs", 0))))
                    percent = int(round(8 + 78 * completed / total))
                    if percent != self.last_console_percent:
                        print(f"[I2V] Sampling: {percent}%", file=sys.__stderr__, flush=True)
                        self.last_console_percent = percent
                except (TypeError, ValueError, OverflowError):
                    pass
            elif event_type == "stage":
                stage = str(event.get("stage", "working")).replace("_", " ").title()
                try:
                    percent = int(round(float(event.get("progress", 0.0)) * 100))
                    print(f"[I2V] {stage}: {percent}%", file=sys.__stderr__, flush=True)
                except (TypeError, ValueError, OverflowError):
                    print(f"[I2V] {stage}", file=sys.__stderr__, flush=True)
            if self.cancel_callback and self.cancel_callback():
                raise PipelineCancelledError("generation_cancelled")
        return len(value)


@dataclass
class I2VPipelineConfig:
    transformer: Path = LTX_GGUF
    gemma: Path = GEMMA_GGUF
    connector: Path = CONNECTOR_PROJECTION
    video_vae: Path = VIDEO_VAE
    audio_vae: Path = AUDIO_VAE
    width: int = 544
    height: int = 256
    num_frames: int = 73
    frame_rate: float = 24.0
    num_inference_steps: int = 8
    seed: int = 1234
    gpu_layers: int = 15
    safety_free_mib: int = 512
    blocks: str = DEFAULT_BLOCKS
    output_dir: Path = Path("outputs/generated")
    lora_path: Path | None = None
    lora_scale: float = 1.0


class I2VPipeline:
    """Generate an audio/video MP4 conditioned on a reference image.

    The pipeline owns its configuration and invokes the implementation in
    pipelines.runtime directly and does not depend on the CLI layer.
    """
    def __init__(self, config: I2VPipelineConfig | None = None, **overrides):
        self.config = replace(config) if config is not None else I2VPipelineConfig()
        for key, value in overrides.items():
            if not hasattr(self.config, key):
                raise TypeError(f"Unknown pipeline option: {key}")
            setattr(self.config, key, value)

    def __call__(
        self,
        prompt: str,
        image,
        *,
        width=None,
        height=None,
        num_frames=None,
        frame_rate=None,
        num_inference_steps=None,
        seed=None,
        output_path=None,
        output_type="np",
        return_dict=True,
        progress_callback=None,
        cancel_callback=None,
        lora_path=None,
        lora_scale=None,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt_must_be_non_empty")
        if output_type not in {"np", "pt", "path"}:
            raise ValueError("output_type_must_be_one_of_np_pt_path")
        c = self.config
        values = {
            "width": c.width if width is None else width,
            "height": c.height if height is None else height,
            "frames": c.num_frames if num_frames is None else num_frames,
            "fps": c.frame_rate if frame_rate is None else frame_rate,
            "steps": c.num_inference_steps if num_inference_steps is None else num_inference_steps,
            "seed": c.seed if seed is None else seed,
        }
        for key in ("width", "height", "frames", "steps", "seed"):
            value = values[key]
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{key}_must_be_an_integer")
        if values["steps"] <= 0:
            raise ValueError("num_inference_steps_must_be_positive_integer")
        if min(values["width"], values["height"], values["frames"]) <= 0 or values["fps"] <= 0:
            raise ValueError("video_geometry_must_be_positive")

        temporary_image = None
        if isinstance(image, Image.Image):
            handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            temporary_image = Path(handle.name)
            handle.close()
            image.convert("RGB").save(temporary_image)
            image_path = temporary_image
        else:
            image_path = Path(image).expanduser()
            if not image_path.is_file():
                raise FileNotFoundError(str(image_path))

        output = Path(output_path) if output_path else (Path(c.output_dir) / "i2v.mp4" if output_type == "path" else None)
        selected_lora = c.lora_path if lora_path is None else lora_path
        selected_lora_scale = c.lora_scale if lora_scale is None else lora_scale
        args = SimpleNamespace(
            image=image_path,
            prompt=prompt,
            width=int(values["width"]),
            height=int(values["height"]),
            frames=int(values["frames"]),
            fps=float(values["fps"]),
            steps=int(values["steps"]),
            seed=int(values["seed"]),
            blocks=c.blocks,
            gpu_layers=int(c.gpu_layers),
            safety_free_mib=int(c.safety_free_mib),
            gguf=Path(c.transformer),
            gemma=Path(c.gemma),
            projection=Path(c.connector),
            vae=Path(c.video_vae),
            audio_vae=Path(c.audio_vae),
            output=output,
            lora_path=str(selected_lora) if selected_lora else None,
            lora_scale=float(selected_lora_scale),
        )
        capture = _ProgressCapture(progress_callback, cancel_callback)
        try:
            with GPU_EXECUTION_LOCK:
                with contextlib.redirect_stderr(capture):
                    status, result, video, audio, sample_rate = _run(args)
            if status != 0 or result.get("status") != "ok":
                if result.get("error_type") == "PipelineCancelledError":
                    raise PipelineCancelledError(result.get("error", "generation_cancelled"))
                raise RuntimeError(result.get("error", "I2V generation failed"))
            if output_type == "np":
                video, audio = video.numpy(), audio.numpy()
            elif output_type == "path":
                video = audio = None
            result["video"] = video
            result["audio"] = audio
            result["audio_sample_rate"] = sample_rate
            return result if return_dict else ((str(output), result.get("media")) if output_type == "path" else (video, audio))
        finally:
            if temporary_image is not None:
                temporary_image.unlink(missing_ok=True)
