"""CPU-only public TIA2V API contract checks."""
from __future__ import annotations

import inspect
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from pipelines import TIA2VPipeline as ExportedTIA2VPipeline
from pipelines import TIA2VPipelineConfig as ExportedTIA2VPipelineConfig
from pipelines.tia2v_pipeline import (
    TIA2VPipeline,
    TIA2VPipelineConfig,
    _frames_for_audio,
    _validate_working_set_trim_interval,
)


def main():
    assert ExportedTIA2VPipeline is TIA2VPipeline
    assert ExportedTIA2VPipelineConfig is TIA2VPipelineConfig
    default = TIA2VPipelineConfig()
    assert default.working_set_trim_interval == 7
    assert _frames_for_audio(3.12, 24.0) == 73
    assert _frames_for_audio(5.0, 24.0) == 121
    try:
        _frames_for_audio(21.0, 24.0)
    except ValueError as exc:
        assert "reference_audio_exceeds_max_video_frames" in str(exc)
    else:
        raise AssertionError("audio_beyond_supported_frame_limit_accepted")
    assert "image" in inspect.signature(TIA2VPipeline.__call__).parameters
    assert inspect.signature(TIA2VPipeline.__call__).parameters["image"].default is None

    configured = TIA2VPipelineConfig(working_set_trim_interval=3)
    assert TIA2VPipeline(configured).config.working_set_trim_interval == 3
    assert TIA2VPipeline(working_set_trim_interval=5).config.working_set_trim_interval == 5
    invalid = (0, -1, True, False, 1.5, "7", None)
    rejected = 0
    for value in invalid:
        try:
            _validate_working_set_trim_interval(value)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError(f"invalid_trim_interval_accepted:{value!r}")
    for value in (0, -1, True, 1.5, "3"):
        try:
            TIA2VPipeline(working_set_trim_interval=value)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError(f"invalid_constructor_trim_interval_accepted:{value!r}")

    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = Path(temp_dir) / "contract.wav"
        sf.write(str(audio_path), np.zeros(16000, dtype=np.float32), 16000)
        for steps in (0, -1):
            pipeline = TIA2VPipeline(TIA2VPipelineConfig(num_inference_steps=steps))
            try:
                pipeline("test prompt", audio_path)
            except ValueError as exc:
                assert "num_inference_steps_must_be_positive_integer" in str(exc)
            else:
                raise AssertionError("invalid_steps_accepted")

    print(json.dumps({
        "status": "ok",
        "test": "tia2v_pipeline_contract",
        "default_trim_interval": default.working_set_trim_interval,
        "config_trim_override": configured.working_set_trim_interval,
        "constructor_trim_override": 5,
        "invalid_trim_values_rejected": rejected,
        "audio_3_12s_at_24fps_frames": 73,
        "optional_image": True,
        "cuda_required": False,
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
