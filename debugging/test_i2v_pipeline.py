"""End-to-end I2V smoke test using the supplied Krea reference image."""
import json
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
    request = Request(
        REFERENCE_IMAGE_URL,
        headers={"User-Agent": "lite_video-i2v-smoke-test"},
    )
    with urlopen(request, timeout=30) as response:
        image_bytes = response.read()
    with Image.open(BytesIO(image_bytes)) as source:
        return source.convert("RGB")


def main():
    image = load_reference_image()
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
