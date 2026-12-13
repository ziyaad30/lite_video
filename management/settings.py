"""Local model paths for this development checkout.

Edit these values when model files move. Model weights are not stored in Git.
"""
from pathlib import Path

MODEL_ROOT = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")

GEMMA_GGUF = MODEL_ROOT / "clip" / "gemma-3-12b-it-Q3_K_S.gguf"
CONNECTOR_PROJECTION = MODEL_ROOT / "clip" / "ltx-2.3-22b-distilled_embeddings_connectors.safetensors"
LTX_GGUF = MODEL_ROOT / "diffusion_models" / "LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf"
