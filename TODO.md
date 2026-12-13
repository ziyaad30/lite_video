# TODO — Lite Video

## 1. Foundation: Sequential Block Streaming

**This is the foundation of the entire project.** Establish and validate sequential block streaming before building the sampler, generation pipeline, or UI around it.

### Required behavior
- [ ] Keep the GGUF model weights resident in CPU RAM.
- [ ] Load and dequantize only the currently active transformer block onto the GPU.
- [ ] Execute that block, then release its GPU weight allocations before loading the next block.
- [ ] Preserve the required activations, residual state, and conditioning data across block transitions; do not discard state needed by later blocks.
- [ ] Never load the full transformer onto the GPU as a fallback.
- [ ] Keep peak GPU memory bounded by the active block, required working activations, and explicitly identified shared components.
- [ ] Handle the actual checkpoint's tensor names, shapes, quantization types, and endpoint-block differences; do not assume every block has an identical layout.
- [ ] Measure CPU RAM, VRAM, load/dequantization time, execution time, and release behavior during focused tests.

### Work required before implementation
- [x] Inventory the 48 main transformer blocks, including the distinct quantization layouts of blocks 0 and 47.
- [ ] Map every tensor to its owning block and identify tensors shared across blocks.
- [x] Inventory the audio and video embedding connectors and their eight inner blocks each, including exact representative tensor names, shapes, and types.
- [x] Map connector tensor names to their operations and determine the execution order of their inner blocks from the official connector implementation.
- [ ] Classify the remaining timestep/adaptive-normalization, patchify, output-projection, scale/shift, and audio/video conditioning tensors by execution role.
- [ ] Decide residency and streaming policy for each non-main-block component from its actual execution role and memory cost. Do not assume the connectors fit on GPU.

### Validation gates
- [ ] Prove that one representative block can be read from the GGUF and materialized on GPU without loading other transformer blocks.
- [ ] Prove that the block executes correctly with required activations/residual state preserved.
- [ ] Prove that its GPU weights are released before the next block is loaded.
- [ ] Prove sequential traversal works across the real checkpoint, including blocks 0 and 47.
- [ ] Confirm measured peak VRAM stays within the intended low-VRAM budget on the GTX 1650 4GB.
- [ ] Record concise JSON-only test results and findings in `dev_notes.md`.

**Do not move on to sampler or end-to-end generation work until this foundation is understood and validated.**
