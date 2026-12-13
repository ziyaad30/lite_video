#!/usr/bin/env python
"""Fast, checkpoint-free validation of the configurable distilled sigma schedule."""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "debugging"))
from test_real_input_conditioned_paired_blocks import BASE_SIGMAS, make_sigma_schedule

def main():
    cases = {}
    for steps in (1, 2, 8, 20, 21, 40, 100):
        schedule = make_sigma_schedule(steps)
        if len(schedule) != steps + 1 or schedule[0] != 1.0 or schedule[-1] != 0.0:
            raise RuntimeError(f"schedule_geometry_failed:{steps}")
        if any(not math.isfinite(v) for v in schedule):
            raise RuntimeError(f"schedule_non_finite:{steps}")
        if any(schedule[i] <= schedule[i + 1] for i in range(steps)):
            raise RuntimeError(f"schedule_not_strictly_descending:{steps}")
        cases[str(steps)] = {"intervals": len(schedule) - 1,
                             "first": schedule[0], "last": schedule[-1]}
    canonical = make_sigma_schedule(8)
    if canonical != BASE_SIGMAS:
        raise RuntimeError("canonical_eight_step_schedule_changed")
    for invalid in (0, -1, -20):
        try:
            make_sigma_schedule(invalid)
        except ValueError:
            continue
        raise RuntimeError(f"non_positive_steps_accepted:{invalid}")
    print(json.dumps({"status":"ok","test":"configurable_distilled_sigma_schedule",
                      "valid_step_counts":list(cases),"cases":cases,
                      "canonical_eight_step_exact":True,
                      "non_positive_rejected":True},separators=(",",":")))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
