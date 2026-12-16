

## Standalone Sulphur 2 — no-reference I2V parity

Branch: `standalone_sulphur2-dev`.

- [x] Match Scalerack image resize/center-crop preprocessing: local user test passed; max absolute difference 0.00196087 against tolerance 0.00392257.
- [x] Match `LTXVImgToVideoInplace` latent insertion and noise-mask semantics using a CPU-only synthetic latent test: samples and mask exactly equal; video latent `[1,128,13,8,17]`, mask `[1,1,13,1,1]`.
- [ ] Match `LTXVEmptyLatentAudio` latent shape, dtype, device, and initialization semantics.
- [ ] Validate no-reference audio/video latent preparation as a combined input contract, without invoking the sampler.
- [ ] Then implement Phase 2 reference-audio encoding and zero-mask/switch semantics.

Keep tests under `temp_tests/` temporary and standalone. Do not import ComfyUI or custom-node modules. No CUDA, model loading, or intermediate file writes for these parity probes.
