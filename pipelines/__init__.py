"""Public API for the independent Sulphur 2 generation pipelines.

Imports are lazy so importing one pipeline does not eagerly import the other.
"""
__all__ = [
    "T2VPipeline", "T2VPipelineConfig", "I2VPipeline", "I2VPipelineConfig",
    "TIA2VPipeline", "TIA2VPipelineConfig", "PipelineCancelledError",
]

def __getattr__(name):
    if name in {"T2VPipeline", "T2VPipelineConfig"}:
        from .t2v_pipeline import T2VPipeline, T2VPipelineConfig
        return {"T2VPipeline": T2VPipeline, "T2VPipelineConfig": T2VPipelineConfig}[name]
    if name in {"I2VPipeline", "I2VPipelineConfig"}:
        from .i2v_pipeline import I2VPipeline, I2VPipelineConfig
        return {"I2VPipeline": I2VPipeline, "I2VPipelineConfig": I2VPipelineConfig}[name]
    if name in {"TIA2VPipeline", "TIA2VPipelineConfig"}:
        from .tia2v_pipeline import TIA2VPipeline, TIA2VPipelineConfig
        return {"TIA2VPipeline": TIA2VPipeline, "TIA2VPipelineConfig": TIA2VPipelineConfig}[name]
    if name == "PipelineCancelledError":
        from .runtime.session import PipelineCancelledError
        return PipelineCancelledError
    raise AttributeError(name)
