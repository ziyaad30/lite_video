"""End-to-end smoke test for the reusable I2V API (requires model assets/GPU)."""
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from pipelines.i2v_pipeline import I2VPipeline, I2VPipelineConfig

IMAGE_URL = "https://raw.githubusercontent.com/ziyaad30/Krea-2-LowVRAM/main/images/krea_t2i_1797069305_1280x720_8steps.png"
PROMPT = "The woman says 'Wow, this pipeline actually works.'"


def main():
    with urlopen(IMAGE_URL, timeout=60) as response:
        image = Image.open(BytesIO(response.read())).convert("RGB")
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
