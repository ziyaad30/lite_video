"""Local model paths for this development checkout.

Edit these values when model files move. Model weights are not stored in Git.
"""
from pathlib import Path

MODEL_ROOT = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")

# Gemma runtime settings. Keep encoder tuning centralized here.
GEMMA_N_BATCH = 256
GEMMA_N_CTX = 8192
GEMMA_N_GPU_LAYERS = 15

# Text encoder and LTX-2.3 conditioning assets.
GEMMA_GGUF = MODEL_ROOT / "clip" / "gemma-3-12b-it-Q3_K_S.gguf"
CONNECTOR_PROJECTION = MODEL_ROOT / "clip" / "ltx-2.3-22b-distilled_embeddings_connectors.safetensors"

# LoRA adapter under test.
LORA = MODEL_ROOT / "loras" / "sulphur_experimental_lora_v1_r1024_fro0.9.safetensors"

# Main distilled transformer.
LTX_GGUF = MODEL_ROOT / "diffusion_models" / "LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf"

# VAEs: needed to establish the correct initial T2V latent geometry and formats.
VIDEO_VAE = MODEL_ROOT / "vae" / "ltx-2.3-22b-distilled_video_vae.safetensors"
AUDIO_VAE = MODEL_ROOT / "vae" / "ltx-2.3-22b-distilled_audio_vae.safetensors"
