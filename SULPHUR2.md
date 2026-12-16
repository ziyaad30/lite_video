

## Standalone I2V parity — 2026-12-16

Branch: `standalone_sulphur2-dev` (kept separate from `comyfy-sulphur2-dev`).

- [x] `temp_tests/test_i2v_preprocess_parity.py`: passed against the Scalerack ndarray reference for a 1344×768 source and 544×256 target. Both paths resized to 544×311 and produced `[1,256,544,3]`; max absolute difference 0.00196087, below tolerance 0.00392257. CPU-only; no ComfyUI imports, model loads, CUDA, or file writes.
- [x] `temp_tests/test_i2v_video_latent_parity.py`: passed. Standalone video samples and noise mask exactly equal the local node-semantics reference. Samples `[1,128,13,8,17]`; mask `[1,1,13,1,1]`, values `[0.0,1.0]`; strength 1.0. CPU-only; no ComfyUI imports, model loads, CUDA, or file writes.
- [ ] Validate empty audio latent construction against `LTXVEmptyLatentAudio` semantics.
- [ ] Validate full no-reference-audio I2V input preparation before involving the sampler.
- [ ] Only after no-reference-audio I2V parity is established, implement reference-audio encoding/mask/switch path.

The video-latent parity test currently uses a synthetic encoded latent and verifies the node's insertion/mask semantics; it does not test VAE image encoding or a full generation.
