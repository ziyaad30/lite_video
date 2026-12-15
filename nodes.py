# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
"""ComfyUI node registration for Sulphur 2."""

from .conditioning.comfy_node import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
