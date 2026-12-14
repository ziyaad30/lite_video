"""Checkpoint-free tests for the reusable pipeline Python API."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

import pipelines.t2v_pipeline as t2v_module
import pipelines.i2v_pipeline as i2v_module
from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig
from pipelines.i2v_pipeline import I2VPipeline, I2VPipelineConfig
from pipelines.runtime.session import PipelineCancelledError


def _fake_result():
    return (
        0,
        {"status": "ok", "media": None},
        torch.zeros((1, 9, 32, 32, 3), dtype=torch.float32),
        torch.zeros((1, 2, 1600), dtype=torch.float32),
        48_000,
    )


def test_t2v_returns_video_and_audio_arrays_without_model_loading(monkeypatch):
    monkeypatch.setattr(t2v_module, "_execute", lambda args, callback=None: _fake_result())
    pipe = T2VPipeline(T2VPipelineConfig(width=32, height=32, num_frames=9))
    video, audio = pipe("test prompt", output_type="np", return_dict=False)
    assert isinstance(video, np.ndarray)
    assert isinstance(audio, np.ndarray)
    assert video.shape == (1, 9, 32, 32, 3)
    assert audio.shape == (1, 2, 1600)


def test_i2v_returns_video_and_audio_arrays_without_model_loading(monkeypatch):
    monkeypatch.setattr(i2v_module, "_run", lambda args: _fake_result())
    pipe = I2VPipeline(I2VPipelineConfig(width=32, height=32, num_frames=9))
    image = Image.new("RGB", (32, 32))
    video, audio = pipe("test prompt", image, output_type="np", return_dict=False)
    assert isinstance(video, np.ndarray)
    assert isinstance(audio, np.ndarray)
    assert video.shape == (1, 9, 32, 32, 3)
    assert audio.shape == (1, 2, 1600)


@pytest.mark.parametrize("pipeline_factory,call", [
    (lambda: T2VPipeline(T2VPipelineConfig(width=32, height=32, num_frames=9)),
     lambda pipe: pipe("test", num_inference_steps=0)),
    (lambda: I2VPipeline(I2VPipelineConfig(width=32, height=32, num_frames=9)),
     lambda pipe: pipe("test", Image.new("RGB", (32, 32)), num_inference_steps=0)),
])
def test_non_positive_step_count_is_rejected_before_execution(pipeline_factory, call):
    pipe = pipeline_factory()
    with pytest.raises(ValueError, match="num_inference_steps"):
        call(pipe)


def test_progress_capture_honors_cancellation_at_event_boundary():
    for capture_type in (t2v_module._ProgressCapture, i2v_module._ProgressCapture):
        capture = capture_type(None, cancel_callback=lambda: True)
        with pytest.raises(PipelineCancelledError, match="generation_cancelled"):
            capture.write('{"event":"block_progress"}\\n')
