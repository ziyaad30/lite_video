# Lite Video — Sulphur 2

Standalone, low-VRAM text-to-video (T2V) and image-to-video (I2V) pipelines for Sulphur 2. The project uses sequential model residency and streamed transformer-block execution to support generation on constrained GPUs.

> **Development status:** This project is under active development. Model weights are not included in the repository. Configure your local model and asset paths before running a pipeline.

## Highlights

- Sequential loading and release of heavyweight model components.
- Transformer blocks streamed and executed one at a time.
- Reusable Python T2V and I2V pipeline APIs.
- Structured progress callbacks, with console/UI formatting controlled by the calling application.
- Duration-to-frame conversion using the valid LTX-style frame pattern (8n + 1).
- Explicit per-generation cleanup so applications can release pipeline objects and unused CUDA cache.
- Optional LoRA path and strength configuration.

## Requirements and setup

- Python with the project dependencies installed.
- PyTorch with a CUDA build compatible with your NVIDIA driver (or CPU execution where supported).
- Local Sulphur 2, Gemma, connector, and VAE assets.
- FFmpeg available for media muxing/export.

From the repository root:

~~~powershell
python -m pip install -r requirements.txt
~~~

Configure local model and asset paths in the project settings file: **management/settings.py**. Keep large model files outside Git; do not commit model binaries.

## Standalone T2V example

This example calls the reusable T2V pipeline directly. It demonstrates:

- Converting a requested duration into a valid frame count.
- Selecting a random seed.
- Receiving structured progress events and displaying a live sampling ETA.
- Writing an MP4 to the outputs directory.
- Deleting the pipeline and explicitly cleaning up after generation.

Save as **local_t2v.py** in the repository root.

~~~python
import gc
import json
import math
import random
import time
from pathlib import Path

import torch

from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig


def flush():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()


def seconds_to_ltx_frames(
    seconds: float,
    fps: int = 24,
    mode: str = "nearest",
    min_frames: int = 9,
    max_frames: int = 481,
) -> int:
    """Convert duration to a valid LTX-2.3 frame count (8n + 1).

    mode can be "nearest", "floor", or "ceil".
    """
    raw_frames = seconds * fps
    n_float = (raw_frames - 1) / 8.0

    if mode == "floor":
        n = math.floor(n_float)
    elif mode == "ceil":
        n = math.ceil(n_float)
    elif mode == "nearest":
        n = round(n_float)
    else:
        raise ValueError("mode must be 'nearest', 'floor', or 'ceil'")

    frames = 8 * max(0, n) + 1
    return max(min_frames, min(max_frames, frames))


def ltx_frames_to_seconds(frames: int, fps: int = 24) -> float:
    """Return the duration represented by a frame count."""
    return frames / fps


def report_progress(event, event_started):
    event_type = event.get("event")

    if not hasattr(report_progress, "sampling_started"):
        report_progress.sampling_started = None

    if event_type == "stage":
        stage = event.get("stage", "working")

        if stage in ("sampling", "i2v_sampling"):
            report_progress.sampling_started = time.perf_counter()

        elapsed = time.perf_counter() - event_started
        print(
            f"\n[t2v] {stage} ({elapsed:.1f}s elapsed)",
            flush=True,
        )

    elif event_type == "block_progress":
        completed = event.get("completed_pairs", 0)
        total = event.get("total_pairs", 0)
        percent = (100.0 * completed / total) if total else 0.0

        step = event.get("step", "?")
        steps = event.get("steps", "?")
        completed_blocks = event.get("completed_blocks", "?")
        total_blocks = event.get("total_blocks", "?")

        sampling_elapsed = (
            time.perf_counter() - report_progress.sampling_started
            if report_progress.sampling_started is not None
            else 0.0
        )

        eta_seconds = (
            sampling_elapsed / completed * (total - completed)
            if completed > 0 and total > 0
            else 0
        )

        elapsed_time = time.strftime(
            "%H:%M:%S", time.gmtime(sampling_elapsed)
        )
        eta = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))

        print(
            f"\r[t2v] sampling: {percent:5.1f}% "
            f"| step: {step}/{steps} "
            f"| ({completed_blocks}/{total_blocks}) "
            f"| block-step pairs: {completed}/{total} "
            f"| elapsed: {elapsed_time} "
            f"| ETA: {eta}",
            end="",
            flush=True,
        )


def generate_t2v(
    prompt,
    start,
    width=608,
    height=320,
    num_frames=121,
    num_inference_steps=2,
    gpu_layers=25,
    seed=42,
    output="outputs/t2v_test.mp4",
):
    pipe = T2VPipeline(
        T2VPipelineConfig(
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            gpu_layers=gpu_layers,
            seed=seed,
        )
    )

    out = pipe(
        prompt,
        output_path=Path(output),
        output_type="path",
        progress_callback=lambda event: report_progress(event, start),
    )

    del pipe
    flush()
    return out


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()

    started = time.perf_counter()

    seed = random.randint(0, 2**32 - 1)
    frames = seconds_to_ltx_frames(6, fps=24)

    prompt = (
        'a woman with blonde hair tied in a bun, looks at the camera and '
        'says "Wow... this is absolutely amazing. I mean I was actually '
        'generated, using low V-Ram" and she giggles.'
    )

    result = generate_t2v(
        prompt,
        started,
        width=544,
        height=256,
        num_inference_steps=6,
        num_frames=frames,
        seed=seed,
        output=f"outputs/t2v_test_{seed}.mp4",
    )

    print(
        json.dumps(
            {
                "status": result["status"],
                "pipeline": result.get("pipeline", "t2v"),
                "elapsed_seconds": round(time.perf_counter() - started, 1),
                "media": result.get("media"),
            },
            separators=(",", ":"),
        ),
        flush=True,
    )
~~~

Run from the repository root:

~~~powershell
python local_t2v.py
~~~

### Example progress output

~~~text
[t2v] conditioning (0.0s elapsed)
[t2v] sampling (49.8s elapsed)
[t2v] sampling:  35.0% | step: 3/6 | (28/48) | block-step pairs: 168/288 | elapsed: 00:08:20 | ETA: 00:15:29
[t2v] decoding (…s elapsed)
~~~

The ETA is calculated from the average time per completed transformer block-step pair. It updates during sampling and excludes conditioning time.

## Progress callbacks

Pass a progress callback to the pipeline. It receives structured event dictionaries, including stage transitions and block progress. The reusable pipeline does not impose a console format: a standalone script, Flask app, or other client can present progress in its own way.

## Memory cleanup

The example creates a pipeline for a generation, deletes its reference when generation finishes, and then runs cleanup:

~~~python
del pipe
flush()
~~~

The cleanup helper calls garbage collection and clears unused CUDA cache. This is an application-controlled lifecycle pattern; callers decide when to release pipeline instances and when to run cleanup.

## Frame-count rule

The helper selects frame counts of the form:

**frames = 8 × n + 1**

At 24 FPS:

| Requested duration | Selected frames | Actual duration |
|---:|---:|---:|
| 3 seconds | 73 | 3.04 seconds |
| 5 seconds | 121 | 5.04 seconds |
| 6 seconds | 145 | 6.04 seconds |
| 10 seconds | 241 | 10.04 seconds |
| 20 seconds | 481 | 20.04 seconds |

The helper supports nearest, floor, and ceil rounding modes and clamps the result to the configured minimum and maximum.

## Project layout

- **pipelines/** — reusable T2V and I2V pipeline APIs.
- **pipelines/runtime/** — shared runtime components used by the pipelines.
- **engine/** — standalone generation engine and runtime implementation.
- **management/settings.py** — local model and environment path configuration.
- **debugging/** — focused diagnostics and development tests.

## Notes

- Inference-step counts must be positive; zero is invalid.
- Resolution and frame geometry are validated by the pipeline.
- Keep model files local and configure their paths in management/settings.py.
- The standalone example is a direct Python T2V entry point. Flask Studio is a separate application layer built on the reusable pipeline API.
