"""End-to-end I2V smoke test using a user-supplied reference image."""
import argparse
import json
from pathlib import Path

from PIL import Image

from pipelines.i2v_pipeline import I2VPipeline, I2VPipelineConfig


PROMPT = "Animate the scene naturally while preserving the reference image's subject and composition."


def main():
    parser = argparse.ArgumentParser(description="Run an actual I2V generation using your reference image.")
    parser.add_argument("--image", required=True, type=Path, help="Path to the reference image.")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Reference image does not exist: {args.image}")

    with Image.open(args.image) as source:
        image = source.convert("RGB")

    events = []
    pipe = I2VPipeline(I2VPipelineConfig(num_inference_steps=2))
    result = pipe(
        PROMPT,
        image,
        output_path=Path("outputs/generated/reusable_i2v_test.mp4"),
        output_type="path",
        progress_callback=events.append,
    )
    print(json.dumps({
        "status": result["status"],
        "pipeline": result.get("pipeline", "i2v"),
        "progress_events": len(events),
        "media": result.get("media"),
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
