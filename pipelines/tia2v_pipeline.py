# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
"""Reusable text/image-to-video pipeline conditioned on a reference WAV.

The reference audio is encoded for AV guidance and restored after every
sampler step. The original WAV is muxed into the final MP4; the model's
predicted audio lane is diagnostic only. The image input is optional.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import soundfile as sf
from PIL import Image

from management.settings import (
    LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE,
)
from .runtime.generation import DEFAULT_BLOCKS
from .runtime.tia2v_core import run as _run
from .runtime.session import GPU_EXECUTION_LOCK, PipelineCancelledError


def _validate_working_set_trim_interval(value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("working_set_trim_interval_must_be_a_positive_integer")
    return value


def _resolve_working_set_trim_interval(configured, override=None):
    return _validate_working_set_trim_interval(configured if override is None else override)


def _frames_for_audio(duration_seconds: float, fps: float) -> int:
    """Choose the nearest legal causal video frame count to reference duration."""
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("reference_audio_duration_must_be_positive")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("frame_rate_must_be_positive")
    raw = duration_seconds * fps
    if raw > 481:
        raise ValueError("reference_audio_exceeds_max_video_frames")
    steps = max(0, round((raw - 9) / 8))
    candidates = [9 + 8 * max(0, steps + offset) for offset in (-1, 0, 1)]
    candidates = [value for value in candidates if 9 <= value <= 481]
    return min(candidates, key=lambda value: (abs(value - raw), value))


class _ProgressCapture(io.StringIO):
    """Forward compact runtime JSON events and enforce cancellation."""
    def __init__(self, callback, cancel_callback=None):
        super().__init__()
        self.callback = callback
        self.cancel_callback = cancel_callback
        self.pending = ""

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
            if isinstance(event, dict):
                if self.callback:
                    self.callback(event)
                if self.cancel_callback and self.cancel_callback():
                    raise PipelineCancelledError("generation_cancelled")
        return len(value)


@dataclass
class TIA2VPipelineConfig:
    transformer: Path = LTX_GGUF
    gemma: Path = GEMMA_GGUF
    connector: Path = CONNECTOR_PROJECTION
    video_vae: Path = VIDEO_VAE
    audio_vae: Path = AUDIO_VAE
    width: int = 544
    height: int = 256
    frame_rate: float = 24.0
    num_inference_steps: int = 8
    seed: int = 1234
    gpu_layers: int = 15
    safety_free_mib: int = 512
    working_set_trim_interval: int = 7
    blocks: str = DEFAULT_BLOCKS
    output_dir: Path = Path("outputs/generated")
    max_duration_seconds: float | None = None
    lora_path: Path | str | list[Path | str] | tuple[Path | str, ...] | None = None
    lora_scale: float | list[float] | tuple[float, ...] = 1.0


class TIA2VPipeline:
    """Generate video from text + reference WAV, optionally anchored by an image.

    Args:
        prompt: Text instruction for the scene/speech.
        audio: Path to the reference WAV. Its duration determines video geometry.
        image: Optional first-frame image path or Pillow image.
    """
    def __init__(self, config: TIA2VPipelineConfig | None = None, **overrides):
        self.config = replace(config) if config is not None else TIA2VPipelineConfig()
        for key, value in overrides.items():
            if not hasattr(self.config, key):
                raise TypeError(f"Unknown pipeline option: {key}")
            setattr(self.config, key, value)
        _validate_working_set_trim_interval(self.config.working_set_trim_interval)
        if self.config.max_duration_seconds is not None:
            if (isinstance(self.config.max_duration_seconds, bool)
                    or not math.isfinite(float(self.config.max_duration_seconds))
                    or float(self.config.max_duration_seconds) <= 0):
                raise ValueError("max_duration_seconds_must_be_positive")

    def __call__(
        self,
        prompt: str,
        audio,
        image=None,
        *,
        width=None,
        height=None,
        frame_rate=None,
        num_frames=None,
        num_inference_steps=None,
        seed=None,
        output_path=None,
        output_type="np",
        return_dict=True,
        progress_callback=None,
        cancel_callback=None,
        working_set_trim_interval=None,
        max_duration_seconds=None,
        lora_path=None,
        lora_scale=None,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt_must_be_non_empty")
        if output_type not in {"np", "pt", "path"}:
            raise ValueError("output_type_must_be_one_of_np_pt_path")
        audio_path = Path(audio).expanduser()
        if not audio_path.is_file():
            raise FileNotFoundError(str(audio_path))

        c = self.config
        width_value = c.width if width is None else width
        height_value = c.height if height is None else height
        fps_value = c.frame_rate if frame_rate is None else frame_rate
        steps_value = c.num_inference_steps if num_inference_steps is None else num_inference_steps
        seed_value = c.seed if seed is None else seed
        for key, value in (("width", width_value), ("height", height_value),
                           ("num_inference_steps", steps_value), ("seed", seed_value)):
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{key}_must_be_an_integer")
        if int(steps_value) <= 0:
            raise ValueError("num_inference_steps_must_be_positive_integer")
        if int(width_value) < 32 or int(height_value) < 32 or int(width_value) % 32 or int(height_value) % 32:
            raise ValueError("width_height_must_be_positive_multiples_of_32")
        if not math.isfinite(float(fps_value)) or float(fps_value) <= 0:
            raise ValueError("frame_rate_must_be_positive")

        info = sf.info(str(audio_path))
        duration = float(info.duration)
        maximum = c.max_duration_seconds if max_duration_seconds is None else max_duration_seconds
        if maximum is not None:
            if isinstance(maximum, bool) or not math.isfinite(float(maximum)) or float(maximum) <= 0:
                raise ValueError("max_duration_seconds_must_be_positive")
            if duration > float(maximum):
                raise ValueError(f"reference_audio_exceeds_max_duration:{duration:.3f}>{float(maximum):.3f}")

        frames_value = _frames_for_audio(duration, float(fps_value)) if num_frames is None else num_frames
        if isinstance(frames_value, bool) or int(frames_value) != frames_value:
            raise ValueError("num_frames_must_be_an_integer")
        if int(frames_value) < 9 or int(frames_value) > 481 or (int(frames_value) - 9) % 8:
            raise ValueError("num_frames_must_be_9_plus_8k_between_9_and_481")

        temporary_image = None
        if isinstance(image, Image.Image):
            handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            temporary_image = Path(handle.name)
            handle.close()
            image.convert("RGB").save(temporary_image)
            image_path = temporary_image
        elif image is None:
            image_path = None
        else:
            image_path = Path(image).expanduser()
            if not image_path.is_file():
                raise FileNotFoundError(str(image_path))

        trim_interval = _resolve_working_set_trim_interval(
            c.working_set_trim_interval, working_set_trim_interval
        )
        output = Path(output_path) if output_path else (
            Path(c.output_dir) / "tia2v.mp4" if output_type == "path" else None
        )
        selected_lora = c.lora_path if lora_path is None else lora_path
        selected_lora_scale = c.lora_scale if lora_scale is None else lora_scale
        args = SimpleNamespace(
            image=image_path, audio=audio_path, prompt=prompt,
            width=int(width_value), height=int(height_value), frames=int(frames_value),
            fps=float(fps_value), steps=int(steps_value), seed=int(seed_value),
            blocks=c.blocks, gpu_layers=int(c.gpu_layers),
            safety_free_mib=int(c.safety_free_mib),
            working_set_trim_interval=trim_interval,
            gguf=Path(c.transformer), gemma=Path(c.gemma),
            projection=Path(c.connector), vae=Path(c.video_vae),
            audio_vae=Path(c.audio_vae), output=output,
            lora_path=([str(path) for path in selected_lora]
                       if isinstance(selected_lora, (list, tuple))
                       else str(selected_lora)) if selected_lora is not None else None,
            lora_scale=selected_lora_scale,
        )
        capture = _ProgressCapture(progress_callback, cancel_callback)
        try:
            with GPU_EXECUTION_LOCK:
                with contextlib.redirect_stderr(capture):
                    status, result, video, audio_wave, sample_rate = _run(args)
            if status != 0 or result.get("status") != "ok":
                if result.get("error_type") == "PipelineCancelledError":
                    raise PipelineCancelledError(result.get("error", "generation_cancelled"))
                raise RuntimeError(result.get("error", "TIA2V generation failed"))
            result["requested_audio_duration_seconds"] = duration
            result["video_duration_seconds"] = int(frames_value) / float(fps_value)
            result["audio_sample_rate"] = sample_rate
            if output_type == "np":
                video, audio_wave = video.numpy(), audio_wave.numpy()
            elif output_type == "path":
                video = audio_wave = None
            result["video"] = video
            result["audio"] = audio_wave
            return result if return_dict else (
                (str(output), result.get("media")) if output_type == "path"
                else (video, audio_wave)
            )
        finally:
            if temporary_image is not None:
                temporary_image.unlink(missing_ok=True)
