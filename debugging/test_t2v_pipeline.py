"""End-to-end T2V smoke test for the reusable API (requires model assets/GPU)."""
import json
import time
from pathlib import Path

from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig


PROMPT = "A small red fox walks through a snowy forest at sunrise."


def report_progress(event, started):
    event_type = event.get("event")
    elapsed = time.perf_counter() - started

    if event_type == "stage":
        print(
            f"\\n[t2v] {event.get('stage', 'working')} "
            f"({elapsed:.1f}s elapsed)",
            flush=True,
        )
    elif event_type == "block_progress":
        completed = event.get("completed_pairs", 0)
        total = event.get("total_pairs", 0)
        percent = (100.0 * completed / total) if total else 0.0
        step = event.get("step", "?")
        steps = event.get("steps", "?")
        block = event.get("last_block", "?")
        completed_blocks = event.get("completed_blocks", "?")
        total_blocks = event.get("total_blocks", "?")
        print(
            f"\\r[t2v] Sampling: {percent:5.1f}% "
            f"| step {step}/{steps} | block {block} "
            f"({completed_blocks}/{total_blocks}) "
            f"| {completed}/{total} block-step pairs "
            f"| {elapsed:6.1f}s",
            end="",
            flush=True,
        )


def main():
    started = time.perf_counter()
    pipe = T2VPipeline(T2VPipelineConfig(num_inference_steps=2))
    print("[t2v-test] Starting generation (2 steps)...", flush=True)
    result = pipe(
        PROMPT,
        output_path=Path("outputs/generated/reusable_t2v_test.mp4"),
        output_type="path",
        progress_callback=lambda event: report_progress(event, started),
    )
    print()
    print(json.dumps({
        "status": result["status"],
        "pipeline": result.get("pipeline", "t2v"),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "media": result.get("media"),
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
