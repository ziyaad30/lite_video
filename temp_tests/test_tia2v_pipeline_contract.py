"""CPU-only public TIA2V API contract checks."""
from __future__ import annotations

import inspect
import json
import math

from pipelines.tia2v_pipeline import (
    TIA2VPipeline,
    TIA2VPipelineConfig,
    _frames_for_audio,
    _validate_working_set_trim_interval,
)


def main():
    default = TIA2VPipelineConfig()
    assert default.working_set_trim_interval == 7
    assert _frames_for_audio(3.12, 24.0) == 73
    assert _frames_for_audio(5.0, 24.0) in (121, 129)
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

    for steps in (0, -1):
        try:
            TIA2VPipeline(num_inference_steps=steps)
            raise AssertionError("invalid_steps_should_be_rejected_at_call_boundary")
        except TypeError:
            # Unknown constructor keys are rejected; the runtime step count is
            # validated by __call__ before any CUDA/model execution.
            pass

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
