"""End-to-end smoke test for the reusable I2V API (requires model assets/GPU)."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

from pipelines.i2v_pipeline import I2VPipeline, I2VPipelineConfig


PROMPT = "A small paper boat drifts across a calm lake at sunrise."


def main():
    image = Image.new("RGB", (640, 360), (42, 76, 108))
    draw = ImageDraw.Draw(image)
    draw.ellipse((380, 55, 570, 245), fill=(244, 190, 105))
    draw.polygon(((0, 270), (210, 205), (420, 280), (640, 220), (640, 360), (0, 360)),
                 fill=(35, 112, 128))
    draw.polygon(((260, 265), (350, 265), (310, 220)), fill=(226, 226, 213))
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
