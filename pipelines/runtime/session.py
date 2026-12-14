"""Shared serialization for the single-GPU model runtime.

The LTX runtime has a few device/dtype selectors in its low-level numerical
helpers. A single lock protects those selectors and prevents overlapping
heavyweight pipeline stages on one CUDA device.
"""
from threading import RLock

GPU_EXECUTION_LOCK = RLock()


class PipelineCancelledError(RuntimeError):
    """Raised after the active transformer block has safely completed."""
