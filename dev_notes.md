

## Standalone Sulphur 2 I2V parity — 2026-12-16

Work is isolated on `standalone_sulphur2-dev`; do not mix with `comyfy-sulphur2-dev`.

Two user-run parity tests passed:

1. `i2v_preprocess_parity`: Scalerack ndarray reference and standalone PIL preprocessing both produced a 544×256 crop from a 1344×768 image, with identical resized dimensions (544×311). Maximum absolute pixel difference was 0.0019608736 against tolerance 0.0039225686. CPU-only, no ComfyUI imports, model loads, CUDA, or file writes.
2. `i2v_video_latent_parity`: local reference semantics and `build_i2v_conditioning_latent` produced exactly equal samples and noise masks. Shapes: video `[1,128,13,8,17]`, mask `[1,1,13,1,1]`; mask values `[0.0,1.0]`; strength 1.0. CPU-only, no ComfyUI imports, model loads, CUDA, or file writes.

Scope qualification: the video test uses synthetic VAE-encoded latent data. It validates latent insertion and mask behavior only; it does not validate VAE encoding, empty audio latent creation, sampler execution, or end-to-end generation.

Next: establish the standalone empty-audio-latent contract and parity, then validate combined no-reference I2V inputs. Reference-audio support remains Phase 2 and must not be started before the no-reference path is validated.
