"""End-to-end I2V smoke test using the supplied Krea reference image."""
import json
import time
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

from pipelines.i2v_pipeline import I2VPipeline, I2VPipelineConfig


REFERENCE_IMAGE_URL = (
    "https://raw.githubusercontent.com/ziyaad30/Krea-2-LowVRAM/main/"
    "images/krea_t2i_1797069305_1280x720_8steps.png"
)
PROMPT = "The woman smiles, looks at the camera and says 'wow, this is truly amazing... and it works.' Then she shows a thumbs up for the camera."


def load_reference_image():
    print("[i2v-test] Downloading supplied reference image...", flush=True)
    request = Request(
        REFERENCE_IMAGE_URL,
        headers={"User-Agent": "lite_video-i2v-smoke-test"},
    )
    with urlopen(request, timeout=30) as response:
        image_bytes = response.read()
    with Image.open(BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    print(
        f"[i2v-test] Reference image ready: {image.width}x{image.height}",
        flush=True,
    )
    return image


def report_progress(event, started):
    event_type = event.get("event")
    elapsed = time.perf_counter() - started

    if event_type == "stage":
        print(
            f"\\n[i2v] {event.get('stage', 'working')} "
            f"({elapsed:.1f}s elapsed)",
            flush=True,
        )
    elif event_type == "block_progress":
        completed = event.get("completed_pairs", 0)
        total = event.get("total_pairs", 0)
        percent = (100.0 * completed / total) if total else 0.0
        step = event.get("step", "?")
        steps = event.get("steps", "?")
        block = event.get("block", "?")
        print(
            f"\\r[i2v] Sampling: {percent:5.1f}% "
            f"| step {step}/{steps} | block {block} "
            f"| {completed}/{total} block-step pairs "
            f"| {elapsed:6.1f}s",
            end="",
            flush=True,
        )


def main():
    image = load_reference_image()
    started = time.perf_counter()
    pipe = I2VPipeline(I2VPipelineConfig(num_inference_steps=2))
    print("[i2v-test] Starting generation (2 steps)...", flush=True)
    result = pipe(
        PROMPT,
        image,
        output_path=Path("outputs/generated/reusable_i2v_test.mp4"),
        output_type="path",
        progress_callback=lambda event: report_progress(event, started),
    )
    print()
    print(json.dumps({
        "status": result["status"],
        "pipeline": result.get("pipeline", "i2v"),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "media": result.get("media"),
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
