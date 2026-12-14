"""End-to-end smoke test for the reusable T2V API (requires model assets/GPU)."""
import json
from pathlib import Path

from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig


def main():
    events = []
    pipe = T2VPipeline(T2VPipelineConfig(num_inference_steps=2))
    result = pipe(
        "A small red fox walks through a snowy forest at sunrise.",
        output_path=Path("outputs/generated/reusable_t2v_test.mp4"),
        output_type="path",
        progress_callback=events.append,
    )
    print(json.dumps({
        "status": result["status"],
        "pipeline": result.get("pipeline", "t2v"),
        "progress_events": len(events),
        "media": result.get("media"),
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
