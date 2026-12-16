"""CPU-only contract checks for the reusable T2V working-set trim setting."""
from __future__ import annotations

from pipelines.t2v_pipeline import T2VPipeline, T2VPipelineConfig

def main():
    default = T2VPipeline()
    assert default.config.working_set_trim_interval == 7

    configured = T2VPipeline(T2VPipelineConfig(working_set_trim_interval=3))
    assert configured.config.working_set_trim_interval == 3

    overridden = T2VPipeline(working_set_trim_interval=5)
    assert overridden.config.working_set_trim_interval == 5

    per_call = T2VPipeline()
    try:
        per_call("test prompt", working_set_trim_interval=2, decode_output=False)
    except RuntimeError as exc:
        # A valid override proceeds to execution; this contract test must not
        # need CUDA/Gemma. Use invalid values below to verify preflight rejects.
        if "cuda_unavailable" not in str(exc):
            raise
    else:
        raise AssertionError("expected_cuda_unavailable_after_valid_preflight")

    for value in (0, -1, True, 1.5, "7"):
        try:
            T2VPipeline(working_set_trim_interval=value)
        except ValueError as exc:
            assert str(exc) == "working_set_trim_interval_must_be_a_positive_integer"
        else:
            raise AssertionError(f"invalid_constructor_interval_accepted:{value!r}")

    for value in (0, -1, True, 1.5, "7"):
        try:
            per_call("test prompt", working_set_trim_interval=value, decode_output=False)
        except ValueError as exc:
            assert str(exc) == "working_set_trim_interval_must_be_a_positive_integer"
        else:
            raise AssertionError(f"invalid_call_interval_accepted:{value!r}")

    print('{"status":"ok","test":"t2v_working_set_trim_api","default_interval":7,"config_override":3,"constructor_override":5,"invalid_values_rejected":10,"cuda_required":false}')

if __name__ == "__main__":
    main()
