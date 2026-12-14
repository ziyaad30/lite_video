"""End-to-end smoke test for the reusable T2V API (requires configured model assets/GPU)."""
from pathlib import Path
from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig

def progress(event):
    if event.get("event") == "block_progress":
        print(f"step {event['step']}/{event['steps']} block {event.get('block')} "
              f"({event['completed_pairs']}/{event['total_pairs']})", flush=True)

if __name__ == "__main__":
    pipe=T2VPipeline(T2VPipelineConfig(num_inference_steps=2))
    result=pipe(
        "A small red fox walks through a snowy forest at sunrise.",
        output_path=Path("outputs/generated/reusable_t2v_test.mp4"),
        progress_callback=progress,
    )
    print({"status":result["status"],"media":result["media"]})
