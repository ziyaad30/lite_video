"""End-to-end smoke test for the reusable I2V API (requires configured model assets/GPU)."""
from pathlib import Path
from urllib.request import urlopen
from PIL import Image
from io import BytesIO
from pipelines.i2v_pipeline import I2VPipeline, I2VPipelineConfig

IMAGE_URL = "https://raw.githubusercontent.com/ziyaad30/Krea-2-LowVRAM/main/images/krea_t2i_1797069305_1280x720_8steps.png"
PROMPT = "The woman says 'Wow, this pipeline actually works.'"

def progress(event):
    if event.get("event") == "block_progress":
        print(f"step {event['step']}/{event['steps']} block {event.get('block')} "
              f"({event['completed_pairs']}/{event['total_pairs']})", flush=True)

if __name__ == "__main__":
    with urlopen(IMAGE_URL, timeout=60) as response:
        image=Image.open(BytesIO(response.read())).convert("RGB")
    pipe=I2VPipeline(I2VPipelineConfig(num_inference_steps=2))
    result=pipe(
        PROMPT, image,
        output_path=Path("outputs/generated/reusable_i2v_test.mp4"),
        progress_callback=progress,
    )
    print({"status":result["status"],"media":result["media"]})
