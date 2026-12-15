# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
"""ComfyUI node registration for Sulphur 2.

Keep this module limited to node imports and ComfyUI registration mappings.
Model loading, conditioning, sampling, and memory management belong in their
respective implementation modules.
"""

# Sulphur 2 conditioning is not registered yet.
# conditioning/conditioning_v23.py implements LTX-2.3 and is not compatible
# with Sulphur 2; do not register it here.
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
