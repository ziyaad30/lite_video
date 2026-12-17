# Development Notes — Lite Video

## IMPORTANT — PRIMARY MEMORY-OPTIMIZATION REFERENCE

**Main reference for memory-optimization strategy:** [Krea 2 LowVRAM Studio](https://github.com/ziyaad30/Krea-2-LowVRAM).

Use this repository as the primary *engineering/reference point* when reasoning about low-VRAM architecture, model loading order, worker/process isolation, GGUF execution, memory residency, keeping intermediates in RAM, and practical operation on constrained hardware. Review its documented behavior and design lessons when planning the corresponding `lite_video` stages.

**This does not override the absolute code-provenance rule above.** Do not copy, port, adapt, import, or reuse its source code (or code from any other previous user repository). Implement every `lite_video` component independently. The Krea repository is a design and memory-optimization reference, not a source-code dependency. Keep source-derived facts, engineering inferences, and independently authored implementation clearly distinguished.

Initial README facts verified on 2026-12-13: Qwen3-VL prompt encoding runs in an isolated worker that exits before the parent imports Torch/CUDA; the DiT uses a standalone GGUF path; final decode uses a standalone FP32 VAE; intermediate latents remain in memory. These are documented reference behaviors, not yet a claim that the same design is correct for LTX-2.3. Detailed memory-optimization review remains an explicit task.

## ABSOLUTE CODE PROVENANCE RULE — NO OLD REPOSITORY CODE

**Do not access, fetch, inspect, copy, port, adapt, import, or reuse code from the user's previous/old repositories.** This prohibition applies even if a repository is public or was previously connected. The old repository is not a code source or implementation reference. Its being made private is not a request to regain access; do not attempt access.

The new `lite_video` repository must be implemented independently. Allowed sources are: (1) code authored specifically for this new repository, (2) the user's explicitly supplied current-project files/results, and (3) public upstream specifications/documentation used only to understand formats, math, and architecture. External reference code must not be copied or ported. If an idea comes from a public implementation, independently derive and implement it; document the source as a reference, not as reused code. Never claim an old-repository implementation was independently authored.

## NON-NEGOTIABLE WORKFLOW RULE — AUTONOMOUS EXECUTION

**Never wait for the user to say “okay”, “next”, or “continue” between routine steps.** The user has explicitly authorized autonomous progression within the agreed project scope.

When evidence supports a clear next step, immediately:
1. Continue the investigation or implement the next focused change.
2. Run all tests that can be run in the available environment.
3. Update this file and `TODO.md` with findings and remaining work.
4. Commit and push the focused change to GitHub.
5. Give the user the exact local command and request only the compact JSON result needed to continue.

Do not end a response by merely proposing the next step, asking whether to proceed, or waiting for routine approval. Continue until the next real user-side test, a consequential architectural decision, a destructive action, a missing permission, or a genuine blocker. Ask only for that blocker; otherwise keep moving. A local test requiring the user's Windows checkpoint is a handoff point, not a reason to stop all independent work.


## Project direction
- `TODO.md` is the project roadmap. **Priority 1 is sequential block streaming**, the foundation for everything that follows. Complete its inspection, implementation, and validation gates before sampler, end-to-end generation, or UI work.
- Keep `TODO.md` and this file aligned: the TODO tracks outstanding work; this file records architecture constraints, test procedures, and measured findings.

## Project rules (must follow)

### Output and test logging
- Keep every test/debug output short. The user cannot conveniently paste large logs or upload large output files into chat.
- **All output printed by test/debug code must be valid JSON** (prefer one compact JSON object per run).
- Do not print banners, progress prose, tables, tracebacks, or unstructured diagnostic text to stdout.
- On errors, return compact JSON with a short error type/message. Keep traceback output disabled unless specifically requested.
- Do not dump full tensor maps or metadata by default. Add an explicit opt-in flag for verbose/detail output, and warn before using it if it may be large.
- When asking the user to paste results, request only the compact JSON output.

### Architecture and implementation
- This is a brand-new standalone LTX-2.3 implementation. Do not reuse or migrate code from previous LTX-2.3 projects, beta engines, Studio, samplers, caches, or pipelines.
- Use the Krea 2 LowVRAM project as an engineering reference for the **sequential block-streaming approach**, not as a codebase to copy wholesale.
- GGUF transformer weights should remain resident in CPU RAM. Load/dequantize only the active transformer block to GPU, execute it, then release that block's GPU weights before loading the next block.
- Keep activations/residual state alive across block transitions.
- Do not add a full-transformer GPU-loading fallback.
- Inspect the actual LTX-2.3 GGUF tensor layout and architecture before implementing the streaming runtime. Do not assume tensor names, block count, tensor shapes, or quantization details.
- Build incrementally: understand one component, implement it, run a focused test, record the result, then proceed. Avoid broad test suites and premature UI/pipeline work.
- Do not write intermediate latent/debug tensors to disk. Keep intermediate tensors in memory.
- Keep the application standalone; do not import ComfyUI modules.
- Prefer Triton where appropriate. TorchCompile is optional, not a requirement.
- Do not hard-code or cap the sampler step count. Reject zero/non-positive values only.
- Preserve visible progress and cancellation for long-running operations when those workflows are implemented.

## Environment reference
- OS: Windows
- GPU: NVIDIA GeForce GTX 1650, 4 GB VRAM (compute capability 7.5)
- System RAM: 16 GB (approximately 15.9 GB usable)
- Python environment used for model work: Python 3.12
- PyTorch environment reference: PyTorch 2.9.0 + CUDA 12.6
- Triton reference: 3.2.0
- Environment details may change; verify the active environment before relying on them.

## Model checkpoint
- User-provided local checkpoint:
  `C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf`
- This local Windows path is not accessible from the remote development environment. Ask the user to run local inspection scripts and share the compact JSON result; never claim to have inspected the file without evidence.

## Debugging tools

### `debugging/inspect_gguf.py`
- Read-only GGUF structure inspector.
- Uses the Python `gguf` package and `GGUFReader`.
- Does not load tensor payloads, dequantize weights, import PyTorch, allocate CUDA memory, or write files.
- Default checkpoint path is the user-provided LTX-2.3 Q4_K_M path above.
- Basic run:
  ```powershell
  python debugging\inspect_gguf.py
  ```
- Inspect a different checkpoint:
  ```powershell
  python debugging\inspect_gguf.py "D:\path\to\model.gguf"
  ```
- Optional full tensor listing (potentially large; do not request by default):
  ```powershell
  python debugging\inspect_gguf.py --detail
  ```
- Output is one compact JSON object. Default output includes tensor count/types, metadata key names, detected block indices/counts, a few tensor-name samples per block, and a bounded sample of tensors outside detected blocks.
- If the script reports `gguf_import_failed`, check whether the active Python environment has the `gguf` package installed. Do not install or change packages without checking first.

## Findings log

### 2026-12-13 — Repository baseline
- Repository: `ziyaad30/lite_video`
- Initial repository inspection found a minimal `README.md` containing only “Welcome”; no existing implementation or project notes were found at that point.
- Created the `debugging/` directory through the first file at `debugging/inspect_gguf.py`.
- No model architecture conclusions have been made yet. The GGUF inspection result is the first required evidence before designing the block streamer.

### Pending
- [x] Run `python debugging\inspect_gguf.py` locally and capture its JSON output.
- [x] Confirm actual block naming/count, tensor distribution, tensor shapes, and quantization types from the checkpoint.
- [x] Identify shared input/output tensors and all tensors outside transformer blocks.
- [x] Use those findings to design the sequential block-streaming loader.


### 2026-12-13 — Initial GGUF inspection
- Inspector completed successfully against the user's local checkpoint.
- File size: 17,763,015,328 bytes (approximately 16.54 GiB).
- Total tensors: 4,444.
- Detected transformer stack: `transformer_blocks.0` through `transformer_blocks.47` — 48 blocks.
- Every transformer block contains exactly 86 tensors: 4,128 tensors across the 48 blocks.
- Therefore 316 tensors are outside the detected main transformer block stack. The inspector currently shows only a bounded sample of those names; their full inventory and grouping still need inspection.
- Tensor storage types reported:
  - F32: 2,700
  - Q4_K: 1,242
  - Q5_K: 68
  - Q6_K: 322
  - BF16: 112
- GGUF metadata exposes only 10 top-level keys in this reader view, including `config`, `general.architecture`, `general.file_type`, and `model_version`.
- Initial architectural implication: the main transformer has a regular 48 × 86 tensor layout, which is a useful starting point for a block-indexed streamer. This alone does not establish tensor byte sizes, per-block memory requirements, tensor operation mapping, or whether all 86 tensors can be loaded together efficiently.
- Important: do not assume the 316 outside-stack tensors are negligible or all safe to keep on GPU. They include connector and conditioning-related tensors in the sample. Inventory and classify them before choosing residency/loading policy.
- Next inspection should focus on a compact classification of all non-main-block tensor name prefixes and shapes, plus per-block tensor shape/type summaries and estimated stored/dequantized sizes. Keep stdout JSON-only and bounded.


### Autonomous test-and-push workflow
- The user does **not** need to confirm each individual test or the next logical development step.
- Once a test result is reviewed and supports moving forward, proceed directly to the next focused test or implementation step without asking for permission.
- When a change is ready for the user to test, commit and push it to the GitHub repository so the user can pull it and run it locally.
- Do not pause for confirmation between routine, low-risk development steps, test scripts, documentation updates, or GitHub pushes that are within the agreed project scope.
- Ask only when a genuinely important decision is ambiguous, a destructive/consequential action is involved, credentials or permissions are needed, or the next step would materially change the agreed architecture or project scope.
- Keep each push focused and explain briefly what changed and the exact command or action the user should run next.


### 2026-12-13 — Second inspection prepared
- Expanded `debugging/inspect_gguf.py` to classify every tensor outside the main 48-block transformer by top-level name prefix.
- The report now includes per-prefix tensor counts, quantization counts, stored-byte totals when exposed by GGUFReader, bounded name/shape samples, and detected inner `transformer_1d_blocks` indices.
- It now summarizes each main transformer block's tensor count, quantization counts, and stored bytes, and checks whether all 48 blocks have identical shape/type layouts.
- It reports the shape/type groups for block 0 as the representative layout.
- Default output remains one compact JSON object; full tensor listing remains opt-in with `--detail`.
- Corrected the Windows default path and block-name regular expressions after reviewing the committed source.
- This is an inventory-only test: it does not dequantize tensors, create CUDA allocations, or write model data.
- Next user action: pull the latest commit and run `python debugging\\inspect_gguf.py`, then paste the JSON result. Use the default mode only; do not use `--detail`.


### 2026-12-13 — Connector and endpoint layout follow-up
- First expanded inventory confirms the 48 main blocks each contain 86 tensors.
- Main blocks 1–46 each report 249,664,256 stored bytes; blocks 0 and 47 each report 266,613,504 bytes and have a different quantization mix. The all-block layout comparison is therefore correctly false; inspect endpoint and middle layouts separately rather than treating the stack as uniform.
- The outside-main-transformer inventory reports 316 tensors. Audio connector: 129 tensors, 8 inner blocks, 808,125,440 stored bytes. Video connector: 129 tensors, 8 inner blocks, 3,226,862,592 stored bytes. These components are substantial and require their own loading/execution analysis.
- Other non-block groups include timestep/adaptive-normalization modules, patchify projections, output projections, scale/shift tables, and audio/video cross-attention conditioning modules.
- Updated `debugging/inspect_gguf.py` to report shape/type groups for main blocks 0, 1, and 47, plus per-inner-block counts, quantization types, stored bytes, and layout consistency for each connector.
- Next user action: pull and run `python debugging\\inspect_gguf.py`; paste the compact JSON. This remains metadata-only inspection with no tensor dequantization or CUDA work.


### Project roadmap reference — 2026-12-13
- Created `TODO.md` and made **1. Foundation: Sequential Block Streaming** the first and prerequisite project priority.
- The required behavior and validation gates are defined in `TODO.md`: CPU-resident GGUF weights; only the active block materialized on GPU; execute then release before loading the next; preserve activations/residual state; no full-transformer GPU fallback.
- The TODO explicitly includes mapping the main transformer, endpoint differences, audio/video connector inner blocks, and all shared/non-block tensors before selecting their residency policies.
- Sampler, end-to-end generation, and UI work must wait until sequential block streaming is understood and validated.


### 2026-12-13 — Main and connector layout results
- The user's second local GGUF inspection completed successfully. Checkpoint: 17,763,015,328 bytes; 4,444 tensors.
- Main transformer: 48 blocks × 86 tensors. Blocks 1–46 each report 249,664,256 stored bytes and use 52 F32 + 27 Q4_K + 7 Q6_K tensors. Blocks 0 and 47 each report 266,613,504 bytes and use 52 F32 + 34 Q5_K tensors. Do not assume one uniform quantization layout for all blocks.
- Audio connector: 8 inner blocks, each 16 tensors (9 F32 + 7 BF16), 100,884,608 stored bytes per block; all 8 have the same shape/type layout. Total connector inventory: 129 tensors / 808,125,440 bytes, including its learnable registers.- Video connector: 8 inner blocks, each 16 tensors (9 F32 + 7 BF16), 403,095,680 stored bytes per block; all 8 have the same shape/type layout. Total connector inventory: 129 tensors / 3,226,862,592 bytes, including its learnable registers.
- The connector blocks are not safe to treat as small shared GPU-resident components. In particular, a single video connector inner block has a substantial stored footprint relative to the 4 GB GPU. Assess streaming and execution separately for connector blocks.
- Other outside-main-transformer groups include large F32 adaptive-normalization/timestep modules, audio/video cross-attention conditioning modules, patchify projections, output projections, and scale/shift tables. Their names and stored sizes are now inventoried, but their execution roles and lifetimes are not yet mapped.
- All reported byte counts are GGUF stored sizes from metadata, not measured peak GPU allocations. They do not include activation/workspace memory or prove runtime materialization size.
- Architecture conclusion: **sequential streaming must be designed for the main 48-block stack and the two 8-block connector stacks**, plus a separately reasoned policy for the remaining shared modules. Keep activations/conditioning alive where required, but do not load every supporting tensor onto GPU by default.
- Next focused inspection: report the exact tensor names, shapes, and types for each connector inner block (with a compact shared-layout representation), and group the remaining outside-stack tensors by exact tensor suffix/shape/type. This is needed to map operations before implementing any loader.


### 2026-12-13 — Focused component tensor-name inspection prepared
- Added `--components` to `debugging/inspect_gguf.py`.
- This bounded mode reports the exact tensor names, shapes, types, and stored sizes for one representative inner block (block 0) of each connector; the previous inspection established that all eight blocks in each connector share the same shape/type layout.
- It also reports the exact names, shapes, types, and stored sizes of all tensors outside inner connector blocks. This covers the remaining shared/adaptive-normalization, cross-attention conditioning, patchify/output projection, scale/shift, and connector register tensors without dumping all 4,444 tensors.
- Default output is unchanged. Do not combine `--components` with `--detail`; `--detail` is unnecessary for this focused step.
- Next local command: `python debugging\\inspect_gguf.py --components`.
- Goal: use exact tensor names and shapes to map connector internals and shared components before writing any GGUF tensor loader or GPU execution code.

 
### 2026-12-13 — Component tensor inventory results
- The user's `--components` inspection completed successfully on the local 17,763,015,328-byte GGUF (4,444 tensors).
- Main transformer layout details confirmed: block 0 and 47 each contain 52 F32 + 34 Q5_K tensors; blocks 1–46 each contain 52 F32 + 27 Q4_K + 7 Q6_K tensors. All have 86 tensors, but endpoint quantization differs.
- Audio connector inner block 0 exact layout: 16 tensors — 7 BF16 projection/gate/FFN matrices and 9 F32 bias/norm vectors. Matrix shapes are based on width 2048 and FFN width 8192. All 8 inner blocks share the same shape/type layout. The 8 blocks plus learnable registers account for 129 tensors / 808,125,440 stored bytes.
- Video connector inner block 0 exact layout: 16 tensors — 7 BF16 projection/gate/FFN matrices and 9 F32 bias/norm vectors. Matrix shapes are based on width 4096 and FFN width 16384. All 8 inner blocks share the same shape/type layout. The 8 blocks plus learnable registers account for 129 tensors / 3,226,862,592 stored bytes.
- Exact connector tensor inventory identifies self-attention Q/K/V/output projections, Q/K norms, gated-attention projection, and two FFN projections. This identifies the parameter groups, but does not alone prove the connector forward-pass ordering or operation details.
- Exact outside-inner-block inventory identifies:
  - Main `adaln_single` (6 tensors; 675,463,168 stored bytes), including a 4096×36864 F32 linear weight.
  - Audio `audio_adaln_single` (6; 169,959,424 bytes) and `audio_prompt_adaln_single` (6; 52,461,568 bytes).
  - Main `prompt_adaln_single` (6; 205,586,432 bytes).
  - Cross-modal AdaLN groups: `av_ca_a2v_gate_adaln_single` (6; 138,461,184 bytes), `av_ca_audio_scale_shift_adaln_single` (6; 86,032,384 bytes), `av_ca_v2a_gate_adaln_single` (6; 35,676,160 bytes), and `av_ca_video_scale_shift_adaln_single` (6; 339,836,928 bytes).
  - Small patchify/output projections and scale-shift tables, plus connector learnable registers.
- All sizes above are GGUF stored sizes, not runtime GPU allocation measurements. F32 tensors are not quantized in this checkpoint; residency must still be chosen from execution lifetime and available VRAM, not from prefix names alone.
- Inventory stage is now complete enough to stop adding broad tensor dumps. Next stage is architecture mapping against the official LTX-2.3 implementation: identify model/connector forward order, tensor-to-module mapping, shared-module call sites, and tensor lifetimes. Do not copy old project code or begin loader implementation until this map is established.


### 2026-12-13 — Official forward-execution mapping (source review)
- Reviewed the official Lightricks/LTX-2 implementation at commit `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`. The official LTX-2.3 model card identifies this repository as the PyTorch codebase for LTX-2.3. This is reference research only; no code from prior user projects is reused.
- Official model forward prepares video and audio `TransformerArgs` separately, then calls one shared `_process_transformer_blocks` loop over the 48 `transformer_blocks`. At each index it prepares each active modality's block inputs, invokes the same dual-stream block with both modality states, and carries the returned video/audio args to the next index. Thus the main stack is sequential across 48 paired video+audio block calls, not 48 video blocks followed by 48 audio blocks.
- Within each `BasicAVTransformerBlock`, the official forward order is:
  1. Video self-attention with video AdaLN modulation and residual update.
  2. Video text cross-attention and residual update.
  3. Audio self-attention with audio AdaLN modulation and residual update.
  4. Audio text cross-attention and residual update.
  5. Snapshot both stream states, then bidirectional audio-to-video and video-to-audio cross-attention using the pre-cross-attention snapshots. This avoids one direction observing the already-updated result of the other.
  6. Video FFN with AdaLN modulation and residual update.
  7. Audio FFN with AdaLN modulation and residual update.
- The two streams therefore exchange information inside every paired block. Both stream activations, plus the pre-cross-attention snapshots while that phase runs, must remain valid during a block transition. The output of one block becomes the input state for the next; the block weights themselves are the candidate for release after its forward completes.
- Official connector implementation (`Embeddings1DConnector`) first replaces padded prompt positions with repeated learnable registers, builds 1D RoPE frequencies for the sequence, then loops through its connector blocks in order. Each inner connector block performs RMSNorm → self-attention → residual, then RMSNorm → feed-forward → residual; the connector applies a final RMSNorm. The audio and video connector stacks are independent preprocessing stages, not part of the 48 paired diffusion transformer blocks.
- Connector checkpoint tensor names map to attention projections (Q/K/V/output), Q/K norms, optional gated-attention projection, and FFN input/output projections, matching the source module's structure. The checkpoint contains 8 inner blocks per modality; the source class accepts configurable depth, so the exact checkpoint metadata/configuration should be checked when mapping its instantiated depth.
- Main model output processing occurs after all 48 blocks: modality-specific timestep embedding is combined with its scale/shift table, then output RMS/LayerNorm, scale-shift modulation, and output projection are applied separately to video and audio.
- This source review establishes execution ordering and activation dependencies, but does not yet fully map the outside-stack tensor groups (`adaln_single`, prompt/cross-modal AdaLN modules) to their exact preprocessing call sites or quantify runtime workspace. Do not assume every non-block tensor is globally resident on GPU.
- Source references reviewed:
  - `packages/ltx-core/src/ltx_core/model/transformer/model.py`: `_process_transformer_blocks`, `forward`, `_process_output`.
  - `packages/ltx-core/src/ltx_core/model/transformer/transformer.py`: `BasicAVTransformerBlock.__init__` and `forward`.
  - `packages/ltx-core/src/ltx_core/text_encoders/gemma/embeddings_connector.py`: `_BasicTransformerBlock1D` and `Embeddings1DConnector.forward`.
  - Official source commit: `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`.
- Next focused step: inspect the official `LTXModel` initialization/preprocessor/AdaLN modules and Gemma encoder call sites to map every outside-stack tensor to its owner, invocation point, and lifetime. Then design a minimal single-block streaming proof without implementing a sampler.


### 2026-12-13 — Outside-stack execution and lifetime map (official source)
- Reviewed the pinned official source at `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`; this is architecture research, not reused implementation code.
- **Pre-block preparation happens once per model forward (normally once per denoising model evaluation), before the 48-block loop.** `LTXModel.forward` calls the video and audio argument preprocessors first, then enters `_process_transformer_blocks`. The prepared `TransformerArgs` carry token activations, context, timestep embeddings, RoPE, and cross-modal timestep data through all 48 paired block calls.
- **Input projections:** `patchify_proj` and `audio_patchify_proj` are called by each modality's `TransformerArgsPreprocessor.prepare` to project incoming latent tokens before the block loop. Their weights are needed only during preparation; the projected activations remain live for the transformer. Candidate policy: CPU-resident source weights, temporary device materialization for the projection, then release/offload.
- **Primary timestep AdaLN:** `adaln_single` and `audio_adaln_single` are called once per enabled modality by `_prepare_timestep` during preprocessor preparation. Their produced timestep modulation and embedding tensors are stored in `TransformerArgs` and reused by the block stack. The GGUF linear dimensions (video 4096×36864; audio equivalent by its model width) are consistent with 9 modulation values when cross-attention AdaLN is enabled. The AdaLN weights do not need to remain resident for all 48 blocks after preparation.
- **Prompt AdaLN:** `prompt_adaln_single` and `audio_prompt_adaln_single` are optional; when configured, each is evaluated once in preprocessor preparation from modality sigma. The resulting prompt timestep is carried in `TransformerArgs`; weights can be released after preparation. The observed 4096×8192 video linear weight corresponds to 2 output values per feature.
- **Cross-modal AdaLN:** the video preprocessor uses `av_ca_video_scale_shift_adaln_single` and `av_ca_a2v_gate_adaln_single`; the audio preprocessor uses `av_ca_audio_scale_shift_adaln_single` and `av_ca_v2a_gate_adaln_single`. Each is evaluated during preprocessor preparation, not re-run independently in every transformer block. Their scale/shift and gate timestep outputs are stored in the prepared args and consumed across the paired block loop. Therefore these large F32 weights can be staged for preparation and released before main block streaming; the resulting conditioning tensors must remain available.
- **Output heads:** after all 48 paired blocks complete, `_process_output` uses the modality's `scale_shift_table`, non-affine output norm, and `proj_out` (or audio equivalents) once to produce the final velocity/output tokens. These weights are needed after the block loop, not during it. Candidate policy: keep the tiny scale/shift table available or stage it with the head; stage output projection only for final projection and then release. The output activations remain required by the caller.
- **Audio/video connector stacks:** the Gemma prompt path calls `EmbeddingsProcessor.process_hidden_states` after Gemma has encoded the prompt. `create_embeddings` runs the video connector first, then the audio connector. Each connector replaces padded positions with repeated learnable registers, builds RoPE once, loops over its `transformer_1d_blocks`, and applies final RMSNorm. Each inner block performs RMSNorm → self-attention → residual → RMSNorm → FFN → residual. In this checkpoint there are 8 inner blocks in each connector (the official configurator reads the layer count from checkpoint metadata; the source class's constructor default is not a reason to assume two). Connector weights are needed for prompt encoding, not for each diffusion transformer evaluation. Candidate policy: keep connector source weights on CPU and stream its 8 inner blocks one at a time; preserve connector hidden states between blocks; materialize learnable registers for the initial pad replacement; release connector weights after prompt encoding. The final video/audio encodings and mask are conditioning data that must persist for generation.
- **Gemma LLM is separate:** it is loaded from the external Gemma checkpoint, produces raw hidden states, and is then released before the embeddings processor is built in the official prompt-encoder flow. It is not one of the 4,444 tensors in the LTX GGUF. Its own loading/streaming policy is a separate supporting-component task.
- **Important lifetime conclusion:** the large outside-main-stack AdaLN/input tensors are not inherently shared weights that must stay on GPU throughout the 48-block loop. Source call sites show a stage-based lifecycle: prompt encoder → connector stages; per-forward input/timestep preparation → 48 paired blocks; output heads. The data products cross stage boundaries, but most corresponding weights do not. This is the key opportunity to keep GPU residency bounded.
- **Policy status:** the stage boundaries and candidate CPU/temporary-device policy are now mapped. Actual device transfers, peak memory, and release behavior are not yet measured; do not mark the streaming validation gates complete based on source inspection alone.
- Source paths reviewed: `model/transformer/model.py`, `model/transformer/transformer_args.py`, `model/transformer/adaln.py`, `text_encoders/gemma/embeddings_connector.py`, `text_encoders/gemma/embeddings_processor.py`, `text_encoders/gemma/encoders/encoder_configurator.py`, and `ltx-pipelines/utils/blocks/prompt_encoder.py`.

### 2026-12-13 — First GGUF mmap payload test pushed
- Added `debugging/test_gguf_block_mmap.py` to validate the next prerequisite: reading one selected block's stored payload through GGUFReader's file-backed memory map.
- The test defaults to main block 1 (the representative middle-block layout; expected 86 tensors). It validates tensor count, payload byte lengths, file bounds, and that every selected tensor array shares memory with the reader's mmap. It touches each stored byte to ensure the selected payload is actually read, while reporting a checksum and elapsed time.
- This is deliberately **not** a dequantization or GPU test: it imports no PyTorch, allocates no tensor copy, copies 0 payload bytes, and does not touch CUDA. It establishes whether the GGUF reader exposes the exact file-backed slices needed before designing a conversion/staging path.
- Local command: `python debugging\\test_gguf_block_mmap.py`.
- Expected structural result for block 1: `status=ok`, `tensor_count=86`, `payload_bytes=249664256`, `payload_bytes_touched=249664256`, `mmap_backed_tensors=86`, `copied_payload_bytes=0`, `dequantized=false`, `gpu_used=false`. Runtime and checksum are machine/file dependent.
- Next independent work after the user-side result: verify the GGUF quantized tensor conversion APIs and construct a one-tensor CPU dequantization probe, then progress to one-block GPU materialization. Do not claim that mmap access proves block dequantization, GPU execution, or release.


### 2026-12-13 — User-confirmed absolute code provenance boundary
- Explicit rule: no code from any previous/old user repository may be accessed, fetched, inspected, copied, ported, adapted, imported, or reused. The old repository being private does not change or relax this rule; do not attempt access.
- `lite_video` implementation must be authored independently. Public upstream documentation/specifications may be consulted only as reference for format/architecture/math; do not copy or port implementation code. Record source references distinctly from new-project code.

### 2026-12-13 — Single-block mmap test result
- User ran `debugging/test_gguf_block_mmap.py` successfully: `status=ok`, block 1, 86 tensors, 249,664,256 bytes touched, 86 mmap-backed tensor views, bounds valid, 0 copied payload bytes, no dequantization, no GPU use, checksum 30943446941, elapsed 0.566 seconds.
- Conclusion: GGUFReader exposes the selected block's payload as mmap-backed views and the test can touch the full stored payload without copying it. This validates the storage-access prerequisite only; it does not establish quantized conversion correctness, GPU transfer, or execution.
- Added next isolated test `debugging/test_gguf_single_tensor_dequant.py`: it selects one 2D Q4_K/Q5_K/Q6_K matrix from block 1 and uses the installed `gguf.quants.dequantize` API to create one CPU FP32 tensor. It verifies element count and finite values; it does not import PyTorch or use CUDA. The dequantization API is an external format-library interface, not reused code from any user repository.
- Next local command: `python debugging\\test_gguf_single_tensor_dequant.py`.


### 2026-12-13 — Single-tensor CPU dequantization test result
- User ran `debugging/test_gguf_single_tensor_dequant.py` successfully: block 1, `transformer_blocks.1.attn1.to_gate_logits.weight`, Q4_K, shape [32,4096], 73,728 stored bytes → 131,072 FP32 elements / 524,288 bytes; all finite; checksum 0.932571; CPU-only; 0.234 seconds.
- Conclusion: the installed GGUF quantization API can dequantize one selected Q4_K matrix independently from the rest of the block. This test does not yet establish bounded peak memory for a large matrix, GPU transfer, or block execution.
- Next test gate: transfer a single representative dequantized matrix to CUDA, record its exact shape/dtype/bytes and CUDA allocated/reserved memory, then release it and verify allocated memory returns near baseline. Keep the test isolated from full block loading.


### 2026-12-13 — Single-matrix CUDA materialization/release PASS
- User test passed on GTX 1650 4GB: block 1 `transformer_blocks.1.ff.net.0.proj.weight`, Q4_K, [16384,4096]. CPU FP32 and GPU tensor were each 268,435,456 bytes.
- Peak CUDA allocated/reserved: 268,435,456 bytes. After deleting the tensor and emptying cache: allocated=0 and reserved=0, with allocation_released=true. This confirms a single 256 MiB matrix can be materialized on CUDA and released cleanly in isolation.
- Free VRAM changed from 3,456,892,928 to 3,450,601,472 bytes despite allocated/reserved returning to zero. Record this separately; free-driver memory is not identical to PyTorch allocated/reserved accounting.
- Next gate: stage all 86 tensors of one main transformer block sequentially—dequantize one tensor on CPU, transfer it to CUDA, retain its GPU tensor, then proceed to the next. This measures realistic whole-block weight residency without executing a forward pass. A 512 MiB free-VRAM safety reserve aborts before a transfer that would breach the reserve.


### 2026-12-13 — Whole-block CUDA staging result and test correction
- User staged all 86 tensors in main transformer block 1 successfully: 52 F32 + 27 Q4_K + 7 Q6_K. Total dequantized GPU weight footprint was 1,546,781,440 bytes (~1.44 GiB); largest individual tensor 268,435,456 bytes. Peak CUDA allocated was 1,546,783,744 bytes. The complete block fits on the GTX 1650 4GB in this isolated weights-only test, leaving about 1.91 GB free at the staging peak.
- The test reported 32 MiB still allocated after release. Root cause identified: Python's checksum loop variable `value` retained a reference to the final GPU tensor (32 MiB) after `del staged`. The test now explicitly deletes that reference.
- The warning came from passing read-only mmap-backed NumPy arrays to `torch.from_numpy`. The test now copies only arrays whose `flags.writeable` is false before creating the CPU tensor. Quantized payload remains mmap-backed; only the current F32 array is copied into writable CPU storage as needed.
- Re-run the corrected test to verify no warning and allocation returns to baseline. This was a successful 86/86 staging pass; release accounting was a test-harness lifetime bug, not a block-fit failure.


### 2026-12-13 — Corrected complete-block staging PASS
- User reran the corrected block 1 test: all 86 tensors staged; 1,546,781,440 GPU weight bytes; peak allocated 1,546,783,744; after release allocated=0 and reserved=0; allocation_released=true; no NumPy writability warning. Free VRAM after release returned to 3,456,892,928 bytes, matching the initial free reading from the single-matrix test.
- This confirms complete single-block weight residency and clean release, but still does not test block forward execution or activations.
- Added a lifecycle test for blocks 0, 1, and 47 (edge and interior formats): stage one block, release it, verify memory returns to baseline, then proceed to the next. This remains a weight-lifecycle test, not transformer execution.


### 2026-12-13 — Representative sequential block CUDA residency PASS
- User ran `debugging/test_gguf_sequential_block_cuda_cycle.py` successfully for blocks 0, 1, and 47.
- Each block staged all 86 tensors and approximately 1,546,781,440 dequantized GPU weight bytes. Blocks 0 and 47 use 52 F32 + 34 Q5_K; block 1 uses 52 F32 + 27 Q4_K + 7 Q6_K.
- For all three blocks, peak allocated CUDA memory was 1,546,783,744 bytes and peak reserved was 1,547,698,176 bytes. Each block was released before the next; allocated and reserved memory returned to 0 each time. `all_blocks_released=true`; elapsed 11.742 seconds.
- Conclusion: representative first, interior, and final main-transformer blocks can be independently staged and fully released on the GTX 1650 4GB without cumulative PyTorch GPU weight residency. This remains weights-only validation; no attention/FFN forward operations or activation/residual lifetime has been tested.
- Next validation: cycle every main transformer block 0–47, reporting aggregate compact JSON rather than 48 verbose per-block records.


## Krea 2 LowVRAM reference review — block-interval working-set trimming (2026-12-13)

Reviewed LOWVRAM_OPTIMIZATION.md (documentation only; no source code reused). Krea's measured strategy uses Windows psapi.EmptyWorkingSet to evict reclaimable pages from the process working set after every configured N completed DiT blocks. Its tested default interval is 7, with an unconditional trim at the final block boundary even when the interval does not divide the stack length. This is separate from CUDA allocator cleanup: it does not clear the CUDA cache, close the GGUF reader, or invalidate tensor/index caches. Krea removed repeated torch.cuda.empty_cache() and gc.collect() from its denoising hot loop; CUDA cache cleanup belongs at stage boundaries. Krea also retains the GGUF reader/index across the denoising run and uses bounded row-tile dequantization for large projections; our current diagnostic does not yet implement tiled transfer.

The user stopped the 48-block diagnostic at 15.1/15.9 GB system RAM. The prior test had no interval working-set trim, so the full traversal was unsafe to continue. This is not a GPU block-residency failure. The test must now trim the Windows working set every 7 completed blocks and at the final boundary, with Python garbage collection at those same boundaries. This only asks Windows to reclaim resident pages; it does not guarantee committed host memory is freed. Keep the 512 MiB free-VRAM guard and per-block CUDA release assertion. Do not call the 48-block traversal passed until the user completes the corrected test.


Test fix pushed: debugging/test_gguf_sequential_block_cuda_cycle.py now calls Windows psapi.EmptyWorkingSet every 7 completed blocks and at the final block, with gc.collect() at those same boundaries. It validates a positive trim interval and reports working_set_trim_interval, working_set_trim_events, and working_set_trim_supported. Default interval is 7. This is an independently authored diagnostic implementation of the documented Krea strategy; no Krea source code was copied. The corrected test has been inspected after push. User-side execution is still required; no 48-block pass is claimed.


### 2026-12-13 — Full 48-block sequential CUDA cycle PASS
- User completed the corrected full-stack test successfully: all 48 main transformer blocks staged and released in sequence; `blocks_released=48`, `all_blocks_released=true`.
- Peak allocated CUDA memory: 1,546,783,744 bytes; peak reserved: 1,547,698,176 bytes; maximum dequantized block weights: 1,546,781,440 bytes (~1.44 GiB).
- Minimum free VRAM while a block was staged: 1,909,194,752 bytes (~1.78 GiB), on a 4,294,639,616-byte CUDA device.
- Baseline allocated/reserved were both zero. Seven Windows working-set trim events completed at interval 7. Total elapsed time: 178.074 seconds.
- Conclusion: full 48-block weight staging/release lifecycle passes on the user's GTX 1650 4GB. This does not yet prove transformer block forward execution, activation/residual retention, or temporary cross-modal attention memory.
- Progress visibility improvement: the sequential-cycle diagnostic now emits compact JSON progress events to stderr when opening the GGUF and after each block has been released. Final aggregate JSON remains on stdout. One short line per completed block; test operations and memory policy are unchanged.
- Next foundation gate: independently map exact single-block forward operations and tensor dependencies, then build a focused one-block operation/activation test accounting for video/audio hidden states, residuals, attention intermediates, and temporary pre-cross-attention snapshots. Do not begin sampler, end-to-end generation, or UI work.


### 2026-12-13 — Main transformer block parameter map diagnostic
- Added `debugging/inspect_transformer_block_map.py`, an independently authored, metadata-only diagnostic for one selected main transformer block (default block 1).
- It reports parameter names, tensor shapes, GGUF types, stored payload bytes, module grouping, and mmap-backed payload counts. It does not dequantize, copy tensor payloads, import PyTorch, allocate CUDA memory, or write files.
- It emits short JSON progress events to stderr while opening the GGUF and one compact JSON result to stdout.
- Purpose: establish the exact GGUF-to-operation parameter map for self-attention, text cross-attention, bidirectional audio/video attention, FFNs, and per-block modulation tables before authoring any block execution code. Public upstream source is used for architecture understanding only; no external or old-repository implementation code is reused.
- Local command: `python debugging\\inspect_transformer_block_map.py`.
- Expected structure for block 1: 86 tensors; type counts 52 F32, 27 Q4_K, 7 Q6_K; all payload views should be mmap-backed. Parameter names/shapes will be confirmed from the user's checkpoint result before implementing the forward-operation diagnostic.


### 2026-12-13 — Main transformer block parameter map PASS
- User ran `debugging/inspect_transformer_block_map.py` successfully on block 1.
- Confirmed 86/86 tensors across 14 module groups; F32=52, Q4_K=27, Q6_K=7; stored payload=249,664,256 bytes; all 86 payloads are mmap-backed.
- Confirmed groups and their role:
  - Video self-attention `attn1` and text cross-attention `attn2`.
  - Audio self-attention `audio_attn1` and text cross-attention `audio_attn2`.
  - Bidirectional audio/video attention: `audio_to_video_attn`, `video_to_audio_attn`.
  - Video/audio FFNs: `ff`, `audio_ff`.
  - Per-block modulation: `scale_shift_table`, `audio_scale_shift_table`, prompt tables, and directional AV cross-attention tables.
- Parameter dimensions confirm video hidden width 4096 and audio hidden width 2048. Video FFN expands to 16384; audio FFN expands to 8192. Cross-modal projections are asymmetric: A2V query/output width 4096 with context/KV width 2048; V2A query/output width 2048 with context/KV width 4096.
- All payloads remain zero-copy mmap views during inventory; no dequantization, PyTorch, or CUDA allocation occurred.
- Architecture operation order was independently reviewed against the pinned public upstream specification. It is reference-only, not implementation code. The block's AV cross-attention retains pre-cross snapshots as references to the current modality states, then applies A2V and V2A updates; FFNs execute after both cross-modal directions.
- This pass validates the checkpoint parameter inventory, not numerical forward correctness or activation memory. Next test must separately measure activation and temporary tensor lifetimes for explicitly supplied video/audio token counts; avoid inventing latent geometry or assuming a particular clip duration.


### 2026-12-13 — Standalone AV connector source added- Added root-level `embeddings_connector.py`, supplied by the user, as the standalone PyTorch implementation imported by the conditioning module through `Path(__file__).with_name("embeddings_connector.py")`.
- Provides 1D connector attention, gated attention, split RoPE, residual FFN, learned-register suffix handling, final RMSNorm, and optional per-block CPU↔execution-device movement.
- No ComfyUI imports. This file was committed as user-provided current-project source; no old private repository code was accessed or reused.
- Important: both source files have been committed but have NOT yet been independently re-tested in the current project environment. The user reports this conditioning implementation was used successfully in their beta workflow; repository validation still needs a reproducible local smoke test and actual GGUF connector state-dict/output checks.
- Remaining required information/artifacts:
  1. Exact custom llama.cpp build/commit or patch exposing `llama_get_gemma3_layer_outputs`.
  3. Exact Gemma GGUF filename/path (model binary remains local).
  4. Exact LTX-2.3 aggregate projection safetensors filename/path and SHA-256 (checkpoint binary remains local).
  5. Compact successful local conditioning test output, if available.
- Connector parameter names are designed to match the loader's per-block `state_dict()` traversal, including `ff.net.0.proj.*` and `ff.net.2.*`; this mapping still needs a local test against the actual connector tensors.

- Added root-level `conditioning_v23.py`, containing the user-provided Gemma layer capture, V2 feature normalization/layout, chunked BF16 aggregate projection on CUDA, GGUF connector parameter loading, video/audio connector execution, and final 6144-wide AV context packaging. It resolves `embeddings_connector.py` from the same directory, matching the root-level file placement.
- The conditioning code expects model files to be supplied by path; no large model/checkpoint binaries were committed.


### 2026-12-13 — Conditioning dependency confirmed; activation diagnostic remains next
- User confirmed the custom locally built llama.cpp wheel is already installed and exposes Gemma layer capture. Local verification result: `{"version":"0.3.17","package":"C:\\Users\\User\\anaconda3\\envs\\wan_312_triton32\\Lib\\site-packages\\llama_cpp\\__init__.py","layer_capture":true}`.
- Do not request the custom binding source/patch again. The separate `ziyaad30/custom_llama_cpp_python` repository is not to be modified.
- The user supplied `conditioning_v23.py` and `embeddings_connector.py` as current-project conditioning material so it would be retained in `lite_video`. Keep this conditioning path recorded; it is separate from the main transformer block streaming milestone. Model binaries remain local.
- Immediate engineering priority is unchanged: build the one-block activation-lifetime diagnostic using the confirmed 86-tensor parameter map and reviewed forward order. Measure video/audio states, attention intermediates, pre-cross snapshots, directional AV intermediates, FFN expansions, peak CUDA allocated/reserved memory, and cleanup. Clearly label synthetic activation measurements as such; they are not a true model forward pass. Do not divert into further conditioning dependency intake before this gate.


### 2026-12-13 — Synthetic one-block activation-lifetime diagnostic authored
- Added `debugging/test_block_activation_lifetime.py` for the immediate post-parameter-map milestone.
- It follows the reviewed paired-stream lifetime order: video self-attention, video text attention, audio self-attention, audio text attention, simultaneous pre-AV snapshots, A2V, V2A using the pre-A2V video snapshot, snapshot release, then video and audio FFN expansion stages.
- The test keeps persistent video/audio activation states and representative text-context buffers alive during the block. It allocates Q/K/V and SDPA output buffers with the configured token geometry, then releases stage-local tensors before recording each boundary.
- Default test-only geometry: 256 video tokens, 128 audio tokens, 1024 context tokens; FP16 activations. CLI flags allow changing all token counts and selecting FP16/FP32. These defaults are diagnostic placeholders, not a claimed production resolution, frame count, or duration.
- By default, it reserves 1,546,781,440 CUDA bytes as an uninitialized placeholder for the measured block-1 FP32 dequantized weight footprint. This makes the activation test's available VRAM more representative of execution while a real block is resident. The placeholder is not model weights and does not validate actual block loading.
- Reports baseline and post-reservation memory, per-stage allocated/reserved/free snapshots, peak allocated/reserved, minimum free memory at sampled stage boundaries, post-cleanup memory, and whether allocations return near baseline. Progress JSON is sent to stderr; one aggregate JSON is sent to stdout.
- **Important limitation:** this is a synthetic activation-lifetime/memory diagnostic, not a real numerical transformer forward. Attention projections and FFN operations are represented by correctly shaped temporary allocations; it does not load GGUF tensors or validate numerical outputs. The A2V/V2A intermediate widths follow the confirmed asymmetric parameter map.
- Local command: `python debugging\\test_block_activation_lifetime.py`.
- Awaiting user-side CUDA execution on the GTX 1650 4GB. Once measured, use the result to refine activation-lifetime estimates before implementing real GGUF-backed projection/attention operations.


### 2026-12-13 — First real GGUF-backed attention-core diagnostic authored
- Added `debugging/test_gguf_video_attn1.py`, an independently authored focused operation test using the actual selected block's `attn1` checkpoint tensors.
- It loads the GGUF block index but only dequantizes the 12 tensors belonging to video self-attention. Quantized Q/K/V, gate, and output matrices are dequantized on CPU, converted to FP16, staged to CUDA for one linear operation, and released before the next matrix is staged. Biases and Q/K RMSNorm weights are loaded as required.
- Executes actual checkpoint-backed Q/K/V linear projections, Q/K RMSNorm, CUDA scaled-dot-product attention, learned gated-attention projection and sigmoid gate, and output projection. The input activation is synthetic FP16 with configurable token count (default 8); the model weights are real GGUF weights.
- Includes compact stderr JSON progress and stdout aggregate JSON with stage snapshots, actual CUDA peak allocated/reserved counters, finite output check, checksum, and cleanup verification.
- Scope is deliberately limited: RoPE, text attention, AV cross-attention, FFN, and block modulation are not yet executed. Therefore this is a real GGUF-backed attention-core operation test, not a complete attention-module parity test or transformer-block forward.
- Local command: `python debugging\\test_gguf_video_attn1.py`.
- Static design review only so far; the script has not been run against the user's local GGUF/CUDA environment. User-side test is required before claiming operation success. The synthetic activation-lifetime diagnostic remains a separate memory-only result.


### 2026-12-13 — Attention diagnostic cleanup failure and fix
- User's first local run executed the actual Q/K/V projections, Q/K RMSNorm, SDPA and learned gate successfully; output was finite (checksum -5134.268066). It failed only the final cleanup assertion: 9,568,256 CUDA allocated bytes remained against a zero-byte baseline.
- Corrected the inference-only runner by applying `torch.inference_mode()`, explicitly releasing live output/input/module references, collecting Python garbage, and synchronizing around CUDA cache cleanup before taking the final memory snapshot.
- This is a corrective hypothesis for inference-time tensor lifetime/autograd retention, not yet a verified pass. The user's next rerun must establish whether the remaining allocation is eliminated. Do not mark cleanup passed until then.


### 2026-12-13 — Repeated attention cleanup failure; instrument tensor ownership
- A second local run reproduced exactly 9,568,256 allocated CUDA bytes after cleanup, despite inference mode, explicit deletion of local activation/output references, Python GC, CUDA synchronization, and cache clearing. The operation output remained finite.
- Do not assume this is merely allocator cache: `memory_allocated()` reports live PyTorch allocations, unlike reserved-but-unused cache. The exact owner remains unidentified.
- Added a bounded diagnostic that inspects GC-tracked Python objects after the cleanup snapshot and reports up to 12 CUDA tensor shape/dtype groups and their aggregate bytes. It does not retain tensor objects in the output. This should distinguish Python-referenced tensors from allocations owned outside ordinary GC-tracked tensor objects; if the report is empty or totals differ, use allocator snapshot/record-function instrumentation next.
- Next action is to inspect the returned `live_cuda_tensors` field, then fix the actual owner. Do not loosen the release tolerance or claim success to hide the leak.


### 2026-12-13 — CUDA allocator snapshot replaces Python GC scan
- The Python GC scan returned an empty CUDA tensor list while allocator accounting still showed 9,568,256 allocated bytes. This is not proof of an allocator leak: many PyTorch tensor objects are not visible through `gc.get_objects()`, so that scan cannot identify ownership reliably.
- Removed the GC tensor-type scan (which also triggered a `torch.distributed.reduce_op` deprecation warning) and added a bounded `torch.cuda.memory._snapshot()` report. It captures active allocated blocks, total active bytes, and up to 12 largest blocks with their most recent recorded stack frames.
- The release assertion remains unchanged. Next run should identify whether the remaining blocks are live allocations and, where allocator history is available, their Python allocation sites.


### 2026-12-13 — Two active allocator blocks isolated
- The allocator snapshot confirms the residual 9,568,256 bytes consist of exactly two active blocks: 8,519,680 bytes and 1,048,576 bytes. The prior snapshot contained no stack frames because allocator history had not been enabled before the allocations.
- Enabled bounded allocator history before baseline and test execution, with stack/context capture and a 20,000-entry limit. This should populate allocation frames in the next active-block snapshot. Do not prematurely classify these as harmless CUDA library workspaces; identify their allocation sites first.


### 2026-12-13 — Attention cleanup baseline and GTX 1650 dtype constraints
- Allocator history attributes both residual active blocks to the first real GGUF Q projection call (q=linear_from_gguf(...), test line 133). Their sizes are 8,519,680 and 1,048,576 bytes. The allocation site is the first CUDA GEMM in this process; this is consistent with one-time backend workspace/initialization allocations, but attribution alone does not prove that interpretation.
- Updated the diagnostic to execute and release one real to_q projection before capturing the cleanup baseline. The test now distinguishes cold-start CUDA allocations from allocations retained by the measured attention operation; it still requires the measured run to return to its warmed baseline. Peak counters reset after warmup.
- Hardware/dtype constraint: target is a GTX 1650 (4 GB, compute capability 7.5). Do not assume FP16 is valid for every model component. In particular, the user has observed that VAE FP16 may be unsupported or unsuitable and FP32 may be required. Validate dtype per component; do not impose a global FP16 policy.


### 2026-12-13 — GGUF-backed video self-attention core passes on GTX 1650
- User reran `debugging/test_gguf_video_attn1.py` after adding a real `to_q` warm-up before the measured baseline. Result: `status=ok`, finite output `[1,8,4096]`, checksum 1887.098755, elapsed 2.431 s.
- The cold CUDA baseline was 0 allocated bytes. First-use CUDA GEMM initialized two persistent allocations (8,519,680 and 1,048,576 bytes; 9,568,256 total). These remain active at the warmed baseline and are not attributed to the measured attention pass.
- Warmed baseline allocated 9,633,792 bytes; after the measured Q/K/V, Q/K RMSNorm, SDPA, gate, and output projection plus cleanup, allocated was 9,568,256 bytes (65,536 bytes below warmed baseline). The warmed-baseline release assertion passed. Peak allocated/reserved: 43,393,024 / 56,623,104 bytes.
- This validates a real GGUF-backed video self-attention core operation on NVIDIA GTX 1650 4GB, not a full transformer block. RoPE, text attention, AV cross-attention, FFN, and block modulation remain omitted.
- Keep CUDA warm-up separate from measured test baselines. Do not mislabel first-use backend allocations as a per-operation leak, and do not weaken the warmed-baseline cleanup assertion.
- Dtype policy: GTX 1650 is compute capability 7.5 with 4 GB VRAM. Do not impose one global activation/compute dtype. Validate support and numerical behavior per component. User notes FP16 may not work for VAE operations; FP32 may be required there. This attention test's FP16 pass does not establish VAE FP16 support.

 
### 2026-12-13 — Independent video split-RoPE implementation added
- Added `debugging/ltx_video_rope.py`, authored independently for this repository from the documented LTX split-RoPE mathematics. No upstream source code was copied.
- Position input is explicit `[B,3,T,2]` temporal/vertical/horizontal interval endpoints. The helper supports midpoint positions or interval starts, normalized position axes, axis-frequency construction, per-head frequency layout, identity padding, and split-half rotation.
- Added `debugging/test_ltx_video_rope.py` for shape, finiteness, norm-preservation, and zero-phase identity checks.
- Integrated split RoPE between Q/K RMSNorm and SDPA in `debugging/test_gguf_video_attn1.py`. The diagnostic currently uses a deliberately synthetic 3D position grid (temporal=0, vertical=0, horizontal token index) and the documented defaults theta=10000, max positions [20,2048,2048], midpoint mode. This validates the RoPE operation path, **not yet the production latent patch-coordinate construction**.
- Next local checks: run the standalone RoPE diagnostic, then the GGUF-backed attention diagnostic. The latter now includes RoPE; compare finite output, warmed-baseline cleanup, and peak VRAM. Do not claim full attention parity until actual latent coordinate construction and model configuration are confirmed.

- Architecture cross-check against the pinned public model specification confirms video `Modality.positions` is `[B,3,T,2]`: time/height/width patch interval bounds `[start,end)`; default midpoint mode evaluates RoPE at interval midpoints. The video preprocessor uses `inner_dim=4096`, 32 heads, theta 10000, default max positions [20,2048,2048], and split RoPE. This matches the new helper's frequency tensor layout. Actual patch-bound generation is upstream pipeline input data and is not yet implemented in this diagnostic; the current test grid remains synthetic.

 
### 2026-12-13 — GTX 1650 RoPE run passed; frequency-order audit corrected
- User ran both diagnostics successfully on the GTX 1650. Standalone split-RoPE: finite output, input/output [1,32,8,128], frequency [1,32,8,64], max norm error 0.001708, center-position identity error 0.0. Integrated GGUF-backed attention: finite output [1,8,4096], checksum 2394.302002, elapsed 2.518 s, warmed-baseline cleanup passed (9,568,256 bytes after cleanup vs 9,633,792 baseline), peak allocated/reserved 43,393,024 / 56,623,104 bytes.
- Important audit finding after that run: the initial frequency tensor had the right shape and norm-preserving rotation but flattened its three axes in axis-major order. The pinned public LTX reference defines the flatten order as [token, frequency, axis]. Shape, norm, and identity tests alone did not catch this semantic mismatch.
- Corrected ltx_video_rope.py to flatten [token, frequency, axis], with the expected two leading identity-frequency pads for 4096 dimensions / 3 position axes / 32 heads. Extended the standalone test with an independent equation-level cosine/sine reference comparison.
- Corrected the integrated attention diagnostic metadata: it now explicitly reports rope_applied=true, rope_position_source=synthetic_grid, and no longer lists RoPE among omitted stages. Its earlier result was valid evidence that the operation executed and cleaned up, but the frequency ordering is now corrected and requires a rerun.
- The test still does not construct production patch-coordinate intervals from the actual latent geometry. Do not claim production positional parity until that path is independently implemented and validated.

 
### 2026-12-13 — Video patch-coordinate construction independently implemented
- Inspected the pinned public architecture contract for the standard video patchifier and latent tools. The standard pipeline constructs a patch_size=1 grid in frame/height/width order, with flattened token order frame-major → latent row → latent column. Each patch has [start,end) bounds.
- Derived the position mapping: multiply latent frame/row/column bounds by the VAE spatiotemporal scales (default reference [8,32,32]); apply the causal first-frame temporal correction (add 1 - temporal_scale, clamp at zero); convert temporal pixel coordinates to seconds by dividing by the generation FPS. RoPE then evaluates interval midpoints and normalizes each axis by [20,2048,2048].
- Added independently authored make_video_patch_position_grid() to debugging/ltx_video_rope.py. It creates the actual [B,3,T,2] bounds from latent geometry and does not rely on a synthetic one-dimensional token-index approximation.
- Updated the standalone RoPE diagnostic to test a 2-frame × 2-row × 2-column latent grid at 24 FPS, including explicit expected-coordinate checks for token ordering, spatial stride, temporal stride, and causal first-frame handling.
- Updated the GGUF attention diagnostic to use this patch-coordinate builder. Defaults are a small 2×2×2 latent geometry, 24 FPS, and [8,32,32] scale factors; CLI overrides are available for geometry/FPS/scales. These are diagnostic geometry values, not a production resolution claim. Confirm the checkpoint's actual VAE scale factors before production use.
- Remaining positional caveat: the current diagnostic uses the standard patch_size=1 pipeline and default VAE scales; actual model config values should be checked from the local checkpoint metadata before production integration.

 
### 2026-12-13 — GGUF attention diagnostic extended to video text cross-attention
- Extended debugging/test_gguf_video_attn1.py with a module selector: default attn1 retains video self-attention plus RoPE; --module attn2 executes the video text-cross-attention projection/normalization/SDPA/output path.
- For attn2, Q is projected from the video query activation, K/V from a separate context activation (default 1024 context tokens × 4096 features), and Q/K RMSNorm plus optional learned per-head gate and output projection use the selected block's actual GGUF tensors. Text cross-attention does not apply RoPE in this path.
- Gate parameters are detected from the selected GGUF module; incomplete gate weight/bias pairs fail explicitly, while modules without gating remain supported.
- This diagnostic tests the Attention module operation only. It does not yet include the block-level RMSNorm/AdaLN around attn2, attention masks, or the residual addition; it is not a complete transformer block.
- Local command for the new stage: python debugging\\test_gguf_video_attn1.py --module attn2. Default query tokens=8, context tokens=1024. The existing default invocation remains attn1.


### 2026-12-13 — Corrected RoPE and real video attention validation
- User reran the corrected standalone RoPE diagnostic on the GTX 1650. Result: frequency-reference max error 0.0, latent-coordinate max error 0.0, FP16 norm error 0.0018253, center-position identity error 0.0, finite output.
- User reran the real GGUF-backed video self-attention diagnostic with split RoPE and latent patch-grid coordinates. Result: finite [1,8,4096] output; warmed-baseline cleanup passed; peak allocated/reserved 43,393,024 / 56,623,104 bytes; elapsed 2.597 seconds.
- User ran the real GGUF-backed video text cross-attention diagnostic with 1024 context tokens. Result: finite [1,8,4096] output; warmed-baseline cleanup passed; peak allocated/reserved 68,427,776 / 77,594,624 bytes; elapsed 2.529 seconds.
- Both attention operations use actual block-1 GGUF projection/norm/gate weights. Their activations are synthetic. The 9,568,256-byte post-cleanup allocation is the previously attributed first-GEMM backend allocation; the tests warm the CUDA baseline and retain the strict warmed-baseline release assertion.
- Reviewed the official BasicAVTransformerBlock modulation semantics: video self-attention uses the block table's first three vectors as shift/scale/gate, followed by RMSNorm, affine modulation, attention, and gated residual. Text cross-attention follows post-self-attention RMSNorm, uses table indices 6:9 for query shift/scale/gate, and uses the two-row prompt table for context shift/scale before attention and gated residual. FFN modulation occupies indices 3:6. This is architecture/math reference research only; the new diagnostic is independently authored.
- Added debugging/test_gguf_video_block_prefix.py to exercise the first two video stages sequentially with real GGUF weights and actual block modulation tables. Timestep modulation and activation/context inputs are deterministic synthetic tensors. The diagnostic intentionally excludes audio, bidirectional AV cross-attention, and FFNs; it is not a full transformer block.
- Next local command: python debugging\\test_gguf_video_block_prefix.py. Review the compact JSON result for finite [1,8,4096] output, warmed-baseline cleanup, and peak CUDA allocated/reserved memory. If this passes, extend the real-weight path to audio self/text attention and then paired AV cross-attention/FFN stages.
- Architecture reference: Lightricks/LTX-2 packages/ltx-core/src/ltx_core/model/transformer/transformer.py (BasicAVTransformerBlock, get_ada_values, _apply_text_cross_attention, apply_cross_attention_adaln); pinned source review recorded above. No source code was copied or ported.


### 2026-12-13 — Audio block-prefix diagnostic added
- Added `debugging/test_gguf_audio_block_prefix.py` as the next real-weight diagnostic. It reads the selected block's `audio_attn1`, `audio_attn2`, `audio_scale_shift_table`, and `audio_prompt_scale_shift_table` directly from the GGUF. Audio activation, text context, and timestep modulation tensors are deterministic synthetic inputs.
- Implements the audio 1D split-RoPE equations independently for a single temporal axis. Position bounds follow the official AudioPatchifier causal timing: latent index multiplied by 4, causal offset +1-4, clamped at zero, then converted to seconds using hop length 160 / sample rate 16000. Model defaults used for this diagnostic: theta 10000, audio max position [20], audio inner width 2048, 32 heads × 64 dimensions.
- The diagnostic executes audio self-attention with 1D RoPE, block AdaLN and gated residual, then audio text cross-attention with query and prompt K/V AdaLN plus gated residual. It reports finite output, stage memory, peak CUDA allocation/reservation, and warmed-baseline cleanup.
- Local run is pending: `python debugging\\test_gguf_audio_block_prefix.py`. Expected output shape `[1,8,2048]`; this is not yet a complete paired-stream block. If it passes, next implement bidirectional AV cross-attention using simultaneous pre-cross snapshots, then video/audio FFNs.
- Architecture/math reference reviewed: Lightricks/LTX-2 `model.py` (audio width/head defaults and audio RoPE max position), `transformer_args.py` (position embedding preparation), `components/patchifiers.py` (`AudioPatchifier` causal time bounds), `transformer.py` (`BasicAVTransformerBlock` audio stages). This is independent implementation from the documented equations; no upstream code copied.


### 2026-12-13 — Audio block-prefix diagnostic PASS
- User ran `debugging/test_gguf_audio_block_prefix.py` successfully on NVIDIA GTX 1650 4GB. Real GGUF block-1 audio self-attention and audio text cross-attention projection/norm/gate weights and audio scale-shift/prompt tables were used. Inputs (audio tokens, text context, timestep modulation) were deterministic synthetic tensors.
- Both audio self-attention and text cross-attention executed with AdaLN modulation and gated residuals. Audio self-attention used causal AudioPatchifier time bounds and the independently implemented 1D split-RoPE path. Output `[1,8,2048]`, finite; checksum 167.591629.
- CUDA baseline allocated/reserved 14,123,520 / 44,040,192 bytes. Peak allocated/reserved 35,262,976 / 44,040,192 bytes. After cleanup 9,568,256 / 23,068,672 bytes; warmed-baseline allocation-release assertion passed. Runtime 0.965 seconds.
- Next implementation: bidirectional AV cross-attention, preserving both pre-cross activation snapshots so A2V cannot affect V2A keys/values. Use actual `audio_to_video_attn`, `video_to_audio_attn`, `scale_shift_table_a2v_ca_audio`, and `scale_shift_table_a2v_ca_video` tensors and independently verify the distinct query/key RoPE inputs and timestep modulation. Then implement video/audio FFNs. The existing video and audio prefix tests are separate; no complete paired-stream block has been proven yet.


### 2026-12-13 — Bidirectional AV cross-attention diagnostic added
- Added `debugging/test_gguf_bidirectional_av_cross_attention.py`. It loads the selected block's actual `audio_to_video_attn` and `video_to_audio_attn` modules plus `scale_shift_table_a2v_ca_video` and `scale_shift_table_a2v_ca_audio` from GGUF. It validates expected table shapes (video `[5,4096]`, audio `[5,2048]`) before execution.
- The diagnostic independently implements both directions: A2V uses video queries and audio K/V; V2A uses audio queries and video K/V. Each uses actual GGUF Q/K/V, Q/K RMSNorm, optional head gate and output projection. It applies per-modality scale/shift and output gates from synthetic cross-timestep modulation.
- Both cross-attention directions use 2048 inner attention width (32×64), with separate 1D split-RoPE query/key frequencies derived from synthetic temporal bounds. The RoPE helper follows the reviewed LTX split-RoPE equations; the local test does not yet prove production cross-position preprocessing or real cross-timestep MLP outputs.
- Critical order invariant is explicit: save `video_pre` and `audio_pre`; A2V updates only the output video state, while V2A K/V are still projected from `video_pre`. Thus neither direction observes the other direction's update.
- Local run pending: `python debugging\\test_gguf_bidirectional_av_cross_attention.py`. Expected shapes `[1,8,4096]` and `[1,8,2048]`; check finite values, warmed-baseline cleanup, and peak memory. If it passes, implement the two FFNs and combine all stages into one paired-stream block diagnostic.
- Architecture/math reference reviewed from pinned public upstream `transformer.py`, `transformer_args.py`, `attention.py`, and `rope.py`; used only to independently derive operation order, tensor dimensions, modulation semantics and rotary equations. No upstream source copied.

### 2026-12-13 — Bidirectional AV cross-attention PASS; FFN diagnostic added
- User ran `debugging/test_gguf_bidirectional_av_cross_attention.py` successfully on NVIDIA GTX 1650 4GB. The test used actual GGUF block-1 A2V/V2A projection, Q/K norm, optional gate, and output projection tensors, plus actual per-modality AV scale/shift tables. Both directions consumed the saved pre-cross video/audio activations; V2A did not consume the already-updated A2V video state.
- Outputs were finite with shapes video `[1,8,4096]` and audio `[1,8,2048]`. Peak allocated/reserved CUDA memory was 26,850,304 / 39,845,888 bytes; post-cleanup allocated memory was 9,576,448 bytes and the warmed-baseline release assertion passed. Runtime was 1.228 seconds.
- The AV diagnostic uses synthetic activations, timestep modulation, and temporal positions. It validates the real-weight attention projections and pre-cross snapshot ordering, but not production cross-modal conditioning or position preprocessing.
- Reviewed the pinned public architecture implementation at Lightricks/LTX-2 commit `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`. The video and audio FFNs each use `net.0.proj` (width → 4×width), tanh-approximate GELU, then `net.2` (4×width → width). The block applies RMSNorm, timestep/table modulation rows 3:6 interpreted as shift/scale/gate, then a gated residual. This records architecture math only; no upstream implementation code was copied.
- Added `debugging/test_gguf_video_audio_ffn.py`. It checks expected GGUF projection shapes, warms both GEMM stages for both modalities before measuring, executes actual block-1 FFN weights, applies synthetic per-token timestep modulation with the real scale/shift tables, checks finite outputs, and asserts cleanup against a warmed CUDA baseline. It reports compact JSON and progress events.
- Local GTX 1650 execution is pending: `python debugging\\test_gguf_video_audio_ffn.py`. A pass will complete individual diagnostics for both modality attention prefixes, both AV directions, and both FFNs. The next engineering step is to integrate those stages into one paired-stream block forward while preserving activation lifetimes and pre-cross snapshots. This is still not a full-block pass. Sampler, generation UI, and VAE remain deferred until the block and sequential execution foundation are proven.


### 2026-12-13 — Both modality FFNs validated on GTX 1650
- User ran `debugging/test_gguf_video_audio_ffn.py` successfully with actual block-1 GGUF FFN weights. Video FFN output was finite `[1,8,4096]`; audio FFN output was finite `[1,8,2048]`. Both paths executed RMSNorm, real scale/shift table rows 3:6 plus synthetic timestep modulation, tanh-approximate GELU, output projection, and gated residual.
- Peak CUDA allocated/reserved was 144,777,216 / 159,383,552 bytes. Cleanup returned to 9,601,024 allocated bytes against a warmed baseline of 10,551,296; strict cleanup assertion passed. Runtime 3.392 seconds.
- This completes individual real-weight operation diagnostics for the two modality attention prefixes, both AV cross-attention directions, and both FFNs. It does not yet prove the integrated transformer block, because the stages have so far run in separate processes/tests with synthetic activations.
- Next engineering task is a single integrated paired-stream block diagnostic. It must keep both modality residual streams alive, execute the exact stage order, snapshot both streams before AV cross-attention, and use V2A K/V from the pre-A2V video snapshot. It should load only block-1 module weights needed for execution, preserve warmed-baseline memory assertions, and report compact JSON plus progress events. Keep synthetic timestep modulation/context explicitly marked. Do not begin sampler, generation UI, or VAE implementation until this integrated block passes.


### 2026-12-13 — Integrated paired-stream block diagnostic added
- Added `debugging/test_gguf_integrated_paired_stream_block.py` as the next milestone after separate real-weight tests passed for video self/text attention, audio self/text attention, bidirectional AV attention, and both modality FFNs.
- The integrated diagnostic executes the reviewed full block order with one persistent video and one persistent audio activation stream. Both streams survive their self/text attention stages; both are snapshotted before AV attention; A2V and V2A use the pre-cross snapshots; then video and audio FFNs run on their respective updated residual streams.
- Uses real selected-block GGUF projection weights and modulation tables. Synthetic inputs remain explicit: video/audio tokens, video/audio text contexts, timestep modulation and AV modulation. This is an integrated real-weight block computation, but not yet production conditioning or production prompt encoding.
- Video self-attention receives the 3-axis patch-coordinate RoPE grid. Audio self-attention receives causal audio interval RoPE. AV attention receives temporal intervals, with each video frame interval repeated across its spatial patch tokens so token coordinates align with frame-major video patch ordering.
- The script emits compact aggregate JSON and concise progress records. It validates stage outputs for finite values, records per-stage CUDA memory snapshots, measures peak allocated/reserved memory, and asserts cleanup against a warmed CUDA baseline. It warms representative real projections and both FFN GEMM stages before taking that baseline.
- Configurable defaults are only a small diagnostic: 2×2×2 video patch geometry, 8 audio tokens, and 1024 context tokens. No production maximum geometry or 48-block streaming behavior is implied.
- Local GTX 1650 run is pending: `python debugging\\test_gguf_integrated_paired_stream_block.py`. If this passes, next validate the same integrated block across representative block indices and then establish a sequential all-48-block execution path. No sampler/UI or VAE until those foundations pass.


### 2026-12-13 — Integrated paired-stream block-1 validation passed
- User ran the integrated diagnostic successfully on NVIDIA GTX 1650 using actual block-1 GGUF weights. The complete seven-stage paired-stream block returned finite video/audio outputs with shapes `[1,8,4096]` and `[1,8,2048]`.
- All intermediate stage finiteness checks passed, including both AV directions. The AV stage uses the same pre-cross video/audio snapshots for its two directions.
- CUDA peak allocated: 157,529,600 bytes. Peak reserved: 234,881,024 bytes. Warmed baseline allocated: 23,262,720 bytes. After cleanup allocated: 9,609,216 bytes; the release assertion passed. Runtime: 5.548 seconds.
- Scope: real block-1 attention/FFN projection weights and modulation tables; synthetic token activations, prompt contexts and timestep modulation. This does not validate production conditioning or all 48 blocks.
- Next validation: run the same diagnostic for block indices 0, 24 and 47. These cover the first/last blocks (which have distinct Q5_K layouts) and a middle block. After those pass, build sequential real-weight execution over all 48 paired blocks, retaining modality activations while releasing each block's GPU weights before staging the next. No sampler/UI or VAE yet.


### 2026-12-13 — Representative integrated block layouts PASS
- User ran the complete real-weight paired-stream block diagnostic at block indices 0, 24 and 47 on NVIDIA GTX 1650 4GB. All three passed all seven stages with finite video/audio outputs and warmed-baseline allocation cleanup.
- Each returned video `[1,8,4096]` and audio `[1,8,2048]`; peak allocated/reserved memory was identical across runs: 157,529,600 / 234,881,024 bytes.
- Runtime: block 0 = 7.461 s; block 24 = 5.771 s; block 47 = 6.853 s. Post-cleanup allocated memory was 9,609,216 bytes for all runs.
- This validates first, middle and last block parameter layouts and operation compatibility at diagnostic geometry. Inputs and conditioning remain synthetic; no production conditioning or full 48-block execution has been validated yet.
- Next implementation gate: sequential real-weight paired-stream execution across all 48 blocks. Keep GGUF weights CPU-resident, stage one block at a time, preserve both activation streams, and prove each block's GPU weights are released before the next block is staged. No sampler/UI or VAE until that passes.


### 2026-12-13 — Sequential paired-stream diagnostic added; local run pending
- Added `debugging/test_gguf_sequential_paired_stream.py` to carry persistent video/audio activations through an ordered list of actual GGUF transformer blocks. Default block list is all 48 blocks; `--blocks` supports short pilot subsets.
- GGUF tensors remain CPU/mmap-backed. The existing projection helper dequantizes and stages one matrix at a time in FP16 for each linear operation; no full block or full transformer is materialized on CUDA. Each block's CPU tensor-index maps and modulation tables are released when its execution function returns.
- Video/audio activations, text contexts, timestep modulation, and AV modulation persist across block boundaries. Both AV directions use the same pre-cross snapshots. Timestep/context/AV conditioning and initial activations remain synthetic.
- The diagnostic checks every block's intermediate outputs for finiteness, verifies allocated CUDA memory returns to the persistent-activation baseline at each block boundary, applies a 512 MiB free-VRAM safety margin before each block, and performs Windows working-set trimming every 7 blocks and at the final boundary. It also checks final cleanup against the warmed cold baseline.
- First run a short pilot: `python debugging\\test_gguf_sequential_paired_stream.py --blocks 0,1,2`. If it passes, run the default all-48-block test. This is still diagnostic geometry (8 video tokens, 8 audio tokens, 1024 context tokens), not production conditioning or generation. No sampler/UI or VAE work yet.


### 2026-12-13 — Sequential paired-stream PASS and conditioning package
- Full 48-block sequential paired-stream diagnostic passed on NVIDIA GTX 1650 4GB using actual GGUF transformer weights. Peak CUDA allocated/reserved 158,184,960 / 234,881,024 bytes; minimum free VRAM 3,203,137,536 bytes; max process RSS 2,631,192,576 bytes; minimum system available RAM 2,100,330,496 bytes; elapsed 186.543 s. Both output streams were finite, all block-boundary GPU weight releases passed, and final cleanup passed. Inputs, prompt contexts and timestep/AV conditioning were synthetic; this is not yet a production forward pass.
- Step 2 package layout: `conditioning/conditioning_v23.py` and `conditioning/embeddings_connector.py`. The source implementations were relocated without internal logic changes; the dynamic sibling-file connector import continues to resolve from the new directory.
- Added `debugging/test_conditioning_imports.py`, `debugging/test_gemma_feature_capture.py`, `debugging/test_av_connector.py`, and `debugging/test_conditioning_v23.py`. Hardware validation remains pending. Run the import smoke first, then Gemma capture, video connector, audio connector, and finally end-to-end conditioning.
- Do not proceed to sampler/UI/VAE. The next acceptance target is real Gemma -> aggregate projection -> both real AV connectors -> finite CUDA AV context with width 6144, followed by integration with the 48-block stream.


### 2026-12-13 — Local model paths centralized for conditioning tests
- Added `management/settings.py` with the user's exact local Gemma Q3_K_S and distilled connector safetensors paths, plus the existing LTX-2.3 Q4_K_M transformer GGUF path.
- Q3_K_S is explicitly temporary; switching to Q3_K_M later requires changing one setting. All three relevant diagnostics also retain CLI path overrides.
- `test_gemma_feature_capture.py` now defaults to the configured Gemma path; `test_av_connector.py` defaults to the configured transformer GGUF; `test_conditioning_v23.py` defaults to all three assets and checks file existence before loading.
- The paths are local to the user's Windows machine and have not been verified by this remote repository operation. No model files are added to Git.
- VAE paths are still pending. Both VAE checkpoints are needed to construct correctly shaped/typed initial empty video and audio latents for T2V. Decoding remains out of scope until the latent-generation path works.


### 2026-12-13 — Local VAE paths added
- Extended `management/settings.py` with `VIDEO_VAE` = `models/vae/ltx-2.3-22b-distilled_video_vae.safetensors` and `AUDIO_VAE` = `models/vae/ltx-2.3-22b-distilled_audio_vae.safetensors` under the user's configured Windows model root.
- These checkpoints are required to derive the initial empty video/audio latent geometry and dtype for T2V. VAE decoding remains deferred.
- Next: inspect checkpoint metadata/tensors and independently validate dtype/shape expectations. Do not assume FP16 works for every VAE operation; the user's prior LTX-2.3 testing showed VAE precision must be validated per component.


### 2026-12-13 — Autonomous workflow reminder and T2V latent geometry diagnostic
- Re-read the explicit NON-NEGOTIABLE WORKFLOW RULE: never wait for the user to say “okay”, “next”, or “continue” between routine steps. Continue implementation, available tests, documentation, focused commits/pushes, then provide only the necessary local command and compact JSON handoff. A local test is a handoff point, not a reason to stop independent work.
- Added `debugging/inspect_t2v_latent_geometry.py`. It reads only the video/audio VAE safetensors metadata and computes expected latent shapes from the supplied frame count, FPS, width and height. It does not instantiate either VAE, load checkpoint tensor payloads, import PyTorch, allocate CUDA memory, or write latent data.
- Geometry rules are derived from the user's uploaded runtimes/config: video `[1,128,floor((F+7)/8),H/32,W/32]`; audio `[1,8,round((F/FPS)*(16000/160/4)),16]`. Audio transformer token width is 8×16=128 after the existing AudioPatchifier layout. This does not determine transformer noise dtype or timestep modulation.
- Preserve the Video VAE FP32 compute policy exactly; no VAE implementation or precision changes were made.
- Next local handoff: run `python debugging\\inspect_t2v_latent_geometry.py --frames FRAMES --fps FPS --width WIDTH --height HEIGHT` using the intended T2V geometry, then return its single compact JSON result. Continue independent transformer input/noise contract analysis while awaiting that result.


### 2026-12-13 — T2V audio/video temporal coverage audit
- Rechecked the exact source formulas in `StandaloneVideoVAE`, `AudioVAE.num_of_latents_from_frames`, `AudioVAE.target_shape_from_latents`, `AudioPatchifier._get_audio_latent_time_in_sec`, and the video patchifier causal coordinate conversion. Do not infer synchronization from token-count equality.
- For 73 frames at 24 FPS: video latent T=10 and decoded frame count is exactly 73 (T*8-7). Audio latent T=76 because the source method computes round((73/24)*25). Audio decoder target length is 301 mel frames (T*4-3), equal to 3.01 seconds at a 10 ms mel hop.
- Actual causal temporal support: video RoPE bounds [0, 73/24] = [0, 3.041667] seconds; audio RoPE bounds [0, 301*160/16000] = [0, 3.01] seconds. The last video-frame timestamp span is 72/24 = 3.0 seconds. Therefore audio support is 10 ms beyond the last frame timestamp and 31.667 ms shorter than the video frame-count/container duration; the RoPE end positions differ by 31.667 ms. These are the exact source-derived values, not evidence that audio/video tokens should be one-to-one.
- The 10 video temporal tokens sample 8-frame causal intervals; the 76 audio tokens sample causal 4-mel-frame intervals (first interval is shortened by the causal boundary). Their token counts and centers differ by design; temporal coordinates are both converted to seconds before their modality RoPE is evaluated.
- Extended `debugging/inspect_t2v_latent_geometry.py` to report decoded frame/mel lengths and both modality RoPE time bounds plus the duration deltas. Defaults are 73 frames, 24 FPS, 512x288 so PyCharm Run works without CLI arguments; overrides remain available.
- This closes the latent-count/time-bound audit for the 73-frame case. It does not prove semantic audio/video synchronization of generated content or final decoded mux behavior. Do not change the VAE implementations or precision policies. Next gate is transformer input/noise/timestep contract, with these audited geometry values as the fixed inputs.


### 2026-12-13 — AV cross-attention temporal-position and masking audit
- Verified against the pinned public LTX-2 architecture reference at commit `c3a7efb18256cba2d76cc32f5b47811d7c9ad642` (architecture/math reference only; no source copied): `transformer.py`, `attention.py`, `transformer_args.py`, and `patchifiers.py`.
- The AV cross-attention is **full cross-sequence attention, not timestamp-windowed attention**. The model calls A2V with video queries and audio K/V, then V2A with audio queries and video K/V. It does not pass a pairwise temporal attention mask to either AV attention call. The attention implementation's unmasked path uses non-causal SDPA.
- Each direction receives separate temporal RoPE for its query and key sequence: A2V uses video cross-PE for Q and audio cross-PE for K; V2A reverses those. Cross-PE is generated independently per modality from the time axis only (`positions[:, 0:1, :]`), with interval-midpoint evaluation and a shared temporal max-position of 20 seconds. Video self-attention still uses its full 3-axis (time/height/width) RoPE; audio self-attention uses its 1-axis temporal RoPE.
- The audio patchifier's causal interval coordinates are in seconds: latent index j maps to mel index max(0, 4*j + 1 - 4), then to seconds using hop_length/sample_rate. Video cross temporal coordinates use the video latent temporal intervals, causal first-frame correction, and FPS conversion to seconds. Spatial video tokens at the same latent frame share the same cross temporal coordinate.
- A2V and V2A both consume the same pre-cross video/audio activation snapshots. This was already exercised in the real-weight paired-stream diagnostics.
- Do not confuse the AV cross-attention's per-query `cross_attn_perturbation_mask` with a temporal attention mask. It gates/blends the resulting query output; it does not restrict which audio/video key positions each query may attend to. Self-attention masks and text context masks are separate mechanisms.
- For 73 frames at 24 FPS and 512x288: video Q/K sequence length 1,440 and audio length 76. Each AV direction therefore has 109,440 logical QK pairs per head. Unequal lengths are expected and supported by the attention API. RoPE supplies temporal positional phase; it is not a hard synchronization boundary.
- Extended `debugging/inspect_t2v_latent_geometry.py` to report the two AV attention directions, query/KV lengths, logical QK pair count, separate temporal RoPE semantics, and absence of a temporal mask. This remains metadata/geometry only and allocates no noise tensors.
- Conclusion: current local AV cross-attention diagnostics' separate Q/K RoPE and unmasked SDPA semantics match the pinned architecture reference. This verifies the attention wiring/position policy, not learned synchronization quality or end-to-end generated audio/video alignment.


### 2026-12-13 — T2V latent input, noise dtype, and timestep contract investigation
- Verified the pinned LTX architecture's initial AV latent allocation: video latent shape is channel-first `[B,128,Tv,Hv,Wv]`; audio latent shape is `[B,8,Ta,16]`. Audio duration is derived from the decoded video canvas duration, then `AudioLatentShape.from_duration` rounds duration × 25 latents/second. This agrees with the user's standalone VAE geometry for the tested 73-frame case.
- Patchification contract before the GGUF input projections:
  - Video: `[B,128,Tv,Hv,Wv] -> [B,Tv*Hv*Wv,128]`, frame-major, then latent row, then latent column.
  - Audio: `[B,8,Ta,16] -> [B,Ta,128]`, time-major with channel/frequency flattened in that order.
  - Real GGUF input projection weights are F32 tensors whose PyTorch matrix shapes are video `[4096,128]` and audio `[2048,128]`. The projections therefore produce video width 4096 and audio width 2048. The reverse output projections map back to 128 features per video token and 128 features per audio token.
- The model's `TransformerArgsPreprocessor` applies each patchify projection directly to `modality.latent`; it uses `modality.latent.dtype` as the hidden dtype for timestep embedding and RoPE. The current real-weight 48-block GTX 1650 validation uses FP16 activations and passed. The custom engine's initial transformer noise/latent activation dtype is therefore FP16 for the current GTX 1650 execution path; this is distinct from the user's deliberately FP32 Video VAE compute policy. Do not change the Video VAE.
- Initial Gaussian noise is drawn with the latent state's exact shape, dtype, and device. The official T2V path allocates zero AV latents in the selected model dtype and applies Gaussian noise according to the denoise mask. This establishes that initial noise follows transformer latent dtype, not the Video VAE's internal compute dtype.
- Timestep path from the pinned architecture:
  - Per-token timestep values are derived as `denoise_mask * sigma`; a fully denoised T2V latent has mask 1 at every token, so every token receives the current modality sigma.
  - The transformer multiplies timestep values by `timestep_scale_multiplier` (config default 1000) before AdaLN embedding.
  - AdaLN uses 256 sinusoidal channels (cos/sin order configured with flip), then a two-layer timestep MLP with SiLU, then a final linear producing the modulation vector. For this checkpoint, the existing GGUF tensor inventory indicates 9 modulation rows per token: 3 self-attention, 3 FFN, 3 text-cross-attention, for video width 4096 and audio width 2048.
  - AV cross scale/shift modulation is computed from the receiving modality's timestep; the AV cross gate modulation is computed from the other modality's sigma and `av_ca_timestep_scale_multiplier` (config default 1). Keep timestep and sigma as separate inputs.
  - Prompt-side AdaLN, when enabled by the checkpoint config, is separately conditioned from each modality's sigma.
- The exact checkpoint config can override the source defaults. Added `debugging/test_gguf_transformer_input_projection.py` to read the local GGUF config and real projection/AdaLN tensor metadata, then execute the two real input projections with FP16 synthetic latents at the audited production geometry. It does not instantiate either VAE, load transformer blocks, or write intermediate tensors. Local PyCharm validation is pending.
- Next gate after input projection passes: independently validate the real video/audio AdaLN timestep MLPs and AV scale/shift/gate preparation from actual GGUF weights using a compact synthetic sigma input. Do not begin the sampler or generation pipeline yet.


### 2026-12-13 — Local GGUF input projection validation and checkpoint-specific AdaLN config
- User ran `debugging/test_gguf_transformer_input_projection.py`: PASS.
- Real local GGUF projection weights executed with FP16 synthetic latent tensors at 73 frames / 24 FPS / 512x288:
  - Video `[1,128,10,9,16] -> [1,1440,128] -> [1,1440,4096]`.
  - Audio `[1,8,76,16] -> [1,76,128] -> [1,76,2048]`.
  - All outputs finite; peak CUDA allocation 53,016,576 bytes.
- Confirmed actual local checkpoint config overrides the source defaults: `timestep_scale_multiplier=1000`, `av_ca_timestep_scale_multiplier=1000.0`, `cross_attention_adaln=true`, `use_prompt_adaln_single=true`, `rope_type=split`.
- Important correction to the earlier generic source-default description: AV cross gate timestep scaling must use the actual configured ratio `av_ca_timestep_scale_multiplier / timestep_scale_multiplier`; for this checkpoint the ratio is 1.0. The previous note's default multiplier value of 1 is not applicable to this local GGUF.
- With `cross_attention_adaln=true`, each main block has 9 AdaLN rows, not 6: base self-attention/FFN/output parameters plus 3 text-cross-attention parameters. AV cross-modal AdaLN uses separate checkpoint tensors and separate receiving-modality scale/shift versus opposite-modality gate embeddings. Do not conflate text cross-attention AdaLN with AV cross-attention AdaLN.
- Added `debugging/inspect_gguf_adaln_map.py`, a metadata-only PyCharm diagnostic to list exact GGUF timestep/AdaLN tensor names, shapes, quantization types and stored sizes. It reads no tensor payloads and allocates no CUDA memory. This exact tensor map is required before implementing a real-weight timestep/AV-AdaLN test; do not guess GGUF names or projection dimensions.


### 2026-12-13 — Real GGUF AdaLN tensor map and timestep math
- User ran `debugging/inspect_gguf_adaln_map.py`: PASS. Inventory found 338 matching tensors: 48 blocks × 6 static modulation tables = 288 block tensors, plus 8 standalone AdaLN MLPs × 6 tensors = 48 MLP tensors, plus the two top-level output scale/shift tables.
- Standalone AdaLN MLP prefixes and output coefficients:
  - `adaln_single`: video width 4096, coefficient 9 (36,864 output).
  - `audio_adaln_single`: audio width 2048, coefficient 9 (18,432 output).
  - `prompt_adaln_single`: video width 4096, coefficient 2 (8,192 output).
  - `audio_prompt_adaln_single`: audio width 2048, coefficient 2 (4,096 output).
  - `av_ca_video_scale_shift_adaln_single`: video width 4096, coefficient 4 (16,384 output).
  - `av_ca_audio_scale_shift_adaln_single`: audio width 2048, coefficient 4 (8,192 output).
  - `av_ca_a2v_gate_adaln_single`: video width 4096, coefficient 1 (4,096 output).
  - `av_ca_v2a_gate_adaln_single`: audio width 2048, coefficient 1 (2,048 output).
- Every standalone AdaLN has six F32 tensors: timestep embedder linear_1 weight/bias, linear_2 weight/bias, and final AdaLN linear weight/bias. Run these modules one at a time; never instantiate all as resident FP32 parameters. Largest final projection is video main AdaLN `[36864,4096]` = 603,979,776 stored bytes. The new test stages one matrix at a time in FP16 on CUDA and releases it immediately.
- Exact upstream timestep equations (architecture reference only):
  - Input scalar is multiplied by the relevant configured scale before embedding.
  - 256 sinusoidal channels: half dimension 128, max period 10000, frequency exponent denominator 128 (`downscale_freq_shift=0`), cosine half followed by sine half (`flip_sin_to_cos=true`).
  - Cast sinusoidal embedding to hidden dtype; timestep MLP is linear_1 → SiLU → linear_2; AdaLayerNormSingle then applies another SiLU → final linear.
  - Main video/audio AdaLN uses modality timestep × `timestep_scale_multiplier`.
  - Prompt AdaLN uses modality sigma × `timestep_scale_multiplier`, not the timestep values.
  - AV scale/shift AdaLN uses the receiving modality's timestep × `timestep_scale_multiplier`.
  - AV gate AdaLN uses the *other* modality's sigma × `timestep_scale_multiplier` × (`av_ca_timestep_scale_multiplier / timestep_scale_multiplier`).
- Local checkpoint reports `timestep_scale_multiplier=1000`, `av_ca_timestep_scale_multiplier=1000.0`; hence AV gate factor is 1.0 and both AV scale/shift and gate input values are scaled by 1000, but their source values are still different inputs (receiving timestep vs opposite-modality sigma).
- The config omits `use_prompt_adaln_single`; the pinned model constructor default is True. The actual video/audio prompt AdaLN tensors and per-block prompt tables are present, corroborating that the prompt MLP paths are enabled. Updated metadata inspector to report the resolved default rather than treating missing config as disabled/unknown.
- Per-block table semantics with `cross_attention_adaln=true`:
  - `scale_shift_table` / `audio_scale_shift_table` each have 9 rows: self-attention rows 0:3, FFN rows 3:6, text cross-attention rows 6:9 (query shift/scale/gate).
  - Prompt tables have 2 rows (KV shift/scale), added to the prompt AdaLN output.
  - Each AV table has 5 rows: four scale/shift rows (A2V slice 0:2, V2A slice 2:4) plus one gate row. Video/audio AV scale-shift MLPs use the receiving modality timestep; A2V gate MLP uses audio sigma; V2A gate MLP uses video sigma.
- Added `debugging/test_gguf_adaln_timestep.py`: real-weight execution for all eight MLPs, with one-module/one-matrix-at-a-time GPU staging, actual block-1 tables, finite/shape checks, and compact JSON. It uses distinct but internally consistent per-modality test pairs (video timestep=sigma 0.35; audio timestep=sigma 0.65) so the opposite-modality gate routing is observable. PyCharm validation is pending.


### 2026-12-13 — AdaLN test activation-order correction
- The first user-run `debugging/test_gguf_adaln_timestep.py` returned finite outputs and expected shapes, but a subsequent source audit found the test omitted the second SiLU in `AdaLayerNormSingle`.
- Correct operation order is `linear_1 -> SiLU -> linear_2 -> SiLU -> final linear`: the first SiLU belongs to the timestep embedder; the second is applied by AdaLayerNormSingle after the embedder returns.
- Restored the second SiLU in commit `8b403983cae88eef05ce05cd475184ae578ec5ac`. The previous finite/shape result does not validate the corrected math. Rerun the updated diagnostic before marking the AdaLN execution test complete.


### 2026-12-13 — Corrected real GGUF AdaLN timestep test PASS
- User reran `debugging/test_gguf_adaln_timestep.py` after restoring the AdaLayerNormSingle post-embedder SiLU. PASS on GTX 1650: all eight real GGUF AdaLN paths finite; expected output widths and all combined block-1 table shapes matched.
- Confirmed activation order: timestep embedder `linear_1 -> SiLU -> linear_2`, then AdaLayerNormSingle `SiLU -> final linear`.
- Inputs exercised distinct video/audio timestep and sigma routes: video 350, audio 650 after scaling; A2V gate receives audio sigma 650 and V2A gate receives video sigma 350. Local config values are both 1000, AV factor 1.0, prompt AdaLN enabled by model default.
- Peak CUDA allocated: 311,713,792 bytes. This test loads no VAE and no transformer block. Marked the corrected AdaLN diagnostic complete in `TODO.md`.


### 2026-12-13 — Connector CPU-memory redesign
- The original connector loader was unsafe for the 16-GB system RAM budget: it constructed and retained all eight connector blocks as FP32 CPU parameters before execution. The video connector's full FP32 parameter set is about 3.2 GB before temporary decode/copy overhead. Do not run the previous loader.
- Replaced it with a streamed path. The connector shell contains only the 128 learned registers; each GGUF block is dequantized into one temporary CPU block, transferred to CUDA for its forward, and discarded before the next block is loaded. No all-eight-block FP32 parameter set is retained.
- The streamed block loader validates each tensor shape and finiteness, expects 16 parameters per block, and caps an individual decoded tensor at 320 MiB. The existing CUDA forward path now rejects non-streamed execution to prevent accidental reintroduction of all-block residency.
- Updated \`encode_prompt_v23\` and rewrote \`debugging/test_av_connector.py\` to exercise the same streamed implementation. The test is PyCharm Run friendly (video default, 13 input tokens matching the real Gemma capture test); it exercises learned-register padding to 1,024 tokens, prints compact per-block progress to stderr, and reports peak CUDA allocated/reserved memory. Audio can be selected with the run configuration argument \`--modality audio\`.
- The connector streaming code has been committed but not yet run on the user's local GGUF/GPU. Do not mark connector validation passed until the video and audio runs succeed. End-to-end conditioning remains blocked on those two runs.


### 2026-12-13 — Connector per-block working-set trim and writable GGUF arrays
- Initial video streamed-connector run passed all eight real GGUF blocks and produced finite output [1,1024,4096]. Peak CUDA allocated/reserved: 1,033,896,448 / 1,136,656,384 bytes; elapsed 21.303 s.
- That run revealed two cleanup omissions: the streamed connector released blocks and emptied the CUDA cache but did not invoke Windows psapi.EmptyWorkingSet at each block boundary; learned-register loading also passed a read-only mmap-backed NumPy view to torch.from_numpy.
- Added an after_block callback to connector streaming. Both the standalone connector diagnostic and production conditioning now run gc.collect(), synchronize CUDA, call torch.cuda.empty_cache(), and invoke Windows EmptyWorkingSet(GetCurrentProcess()) after every block. The diagnostic emits one block_trim JSON event per block and reports whether Windows trimming succeeded.
- Changed connector tensor/register decode arrays to explicit writable NumPy copies before torch.from_numpy, eliminating undefined behavior from read-only mmap-backed arrays.
- The first video pass predates these fixes. Rerun video connector diagnostic and verify eight working_set_trimmed:true events and no NumPy writability warning before proceeding to audio.


### 2026-12-13 — Restore established seven-block working-set trim cadence
- Correction: connector block modules are still released after each block, but Windows process working-set trimming must follow the established sequential-transformer policy: every 7 blocks and at the final boundary, not every block.
- Updated the connector cleanup callback accordingly. For its 8 blocks, Windows EmptyWorkingSet is called only after zero-based block indices 6 and 7. Other block boundaries do not invoke gc/empty_cache/working-set trimming through this callback.
- Diagnostic output now emits working_set_trim events only when an actual Windows trim is performed. The 8-block run should therefore report exactly two successful trim events on Windows.


### 2026-12-13 — Streamed AV connector validation PASS
- Video connector: all 8 real GGUF blocks passed using one-block-at-a-time loading; output `[1,1024,4096]`, finite; peak CUDA allocated/reserved 1,033,896,448 / 1,136,656,384 bytes; elapsed 17.421 s. No NumPy non-writable warning was reported.
- Audio connector: all 8 real GGUF blocks passed using one-block-at-a-time loading; output `[1,1024,2048]`, finite; peak CUDA allocated/reserved 320,406,016 / 396,361,728 bytes; elapsed 7.248 s.
- Both modalities keep the full connector off-device and release each streamed block after execution. The video diagnostic reported working-set trim events after block indices 6 and 7.
- Next gate: run `debugging/test_conditioning_v23.py` to validate the complete real Gemma capture → aggregate projection → video/audio connector path and verify finite CUDA AV context `[1,1024,6144]` plus boolean attention mask `[1,1024]`. Do not begin sampler or generation/UI work before this passes.


### 2026-12-13 — End-to-end real text conditioning PASS
- User-run `debugging/test_conditioning_v23.py` completed successfully on the GTX 1650.
- All three sources were real: Gemma-3-12B captured layer features, the aggregate embeddings projection safetensors, and the 8-block video/audio connector weights from the transformer GGUF.
- Video connector: CUDA, one block staged at a time, FP32 output `[1,1024,4096]`.
- Audio connector: CUDA, one block staged at a time, FP32 output `[1,1024,2048]`.
- Final AV context: finite FP32 CUDA `[1,1024,6144]`; attention mask `[1,1024]`; elapsed 46.706 s.
- This closes the real text-conditioning validation gate. Do not repeat its component tests unless the implementation changes.
- Next engineering gate: feed this real AV context and mask into the sequential paired-stream transformer path in place of synthetic text contexts. First validate representative blocks with real conditioning, then assess a full 48-block conditioned traversal. Keep the current latent geometry configurable and test-only until the full input/position/timestep contract is wired. No sampler or UI yet.


### 2026-12-13 — Real conditioning wired into paired-stream diagnostic (local validation pending)
- Updated `debugging/test_gguf_sequential_paired_stream.py` with opt-in `--real-conditioning`. Its existing default behavior remains the synthetic-input, full 48-block test.
- Real-conditioning mode calls the validated `encode_prompt_v23` path using the diagnostic's already-open GGUF reader, avoiding a second transformer GGUF mapping. PyCharm defaults to representative transformer blocks 0, 1, 24, and 47; the prompt matches the prior conditioning diagnostic.
- The returned real AV context is validated as finite CUDA data with shape `[1,1024,6144]`. Its feature dimension is split into video `[1,1024,4096]` and audio `[1,1024,2048]`, then cast to the existing FP16 transformer activation dtype. This preserves the 1,024-token sequence independently for both modalities.
- The returned boolean mask is shape-checked and required to be all-valid. The current conditioning connector pads with learned registers and returns a full valid 1,024-token context; therefore the existing text cross-attention path, which has no mask argument, receives no masked/padded positions. No unsupported mask behavior was added.
- Initial video/audio token activations and timestep/AdaLN modulation inputs remain synthetic in this integration gate. The test explicitly reports those remaining synthetic inputs; only text conditioning is real.
- Existing block execution order, matrix staging/release, VRAM safety guard, and established seven-block/final-boundary working-set trim cadence are unchanged.
- **Pending local gate:** run `debugging/test_conditioned_paired_stream.py` with the PyCharm Run button and no arguments. It executes real conditioning and transformer blocks 0, 1, 24, and 47. If it passes, the next run is the same diagnostic with `--blocks 0,1,...,47` for the full conditioned traversal. Do not repeat the separate Gemma/connector/conditioning component tests.
- No sampler, generation pipeline, VAE, or UI changes are included.

### 2026-12-13 — Real-conditioned representative transformer blocks PASS
- User ran `debugging/test_conditioned_paired_stream.py` on the GTX 1650. PASS: blocks 0, 1, 24, and 47 executed with real Gemma capture, real aggregate projection, and real streamed video/audio connector weights.
- Output streams were finite with shapes video `[1,8,4096]` and audio `[1,8,2048]`; transformer dtype FP16. Peak CUDA allocated/reserved: 158,184,960 / 226,492,416 bytes; minimum free VRAM 3,211,526,144 bytes; maximum process RSS 1,180,773,376 bytes; minimum available system RAM 6,280,151,040 bytes; elapsed 63.922 seconds. All block GPU weights released at boundaries and final cleanup passed.
- The initial video/audio latent activations and timestep/AdaLN modulation inputs remain synthetic, exactly as this integration gate specifies. Real text contexts are confirmed in the paired transformer execution.
- Representative-block gate is complete. The next gate is the **full 48-block traversal using the same real conditioning path**. Updated the PyCharm runner so its no-argument default now selects blocks 0 through 47; no command-line configuration is needed. Existing synthetic diagnostic defaults remain unchanged.
- Full traversal result is pending. Do not start sampler, generation, or UI work until it passes.


### 2026-12-13 — Full real-conditioned 48-block traversal PASS
- User ran `debugging/test_conditioned_paired_stream.py` with its no-argument PyCharm configuration on the GTX 1650. All 48 real GGUF paired transformer blocks completed with real Gemma capture, real aggregate projection, and real streamed video/audio connector weights.
- Conditioning: 1,024 valid tokens; video context `[1,1024,4096]`; audio context `[1,1024,2048]`. All 48 block indices 0–47 completed.
- Output streams were finite: video `[1,8,4096]`, audio `[1,8,2048]`, FP16 transformer activations.
- Peak CUDA allocated/reserved: 158,184,960 / 226,492,416 bytes; maximum single matrix allocation 134,217,728 bytes; minimum free VRAM 3,211,526,144 bytes.
- Maximum process RSS: 1,929,314,304 bytes; minimum available system RAM: 6,457,421,824 bytes; elapsed 226.337 seconds.
- All block GPU weights were released at every boundary; seven working-set trims completed; final cleanup returned allocated CUDA memory to 9,568,256 bytes and reserved memory to 23,068,672 bytes. Output finite; checksum 37368.018555.
- **Conditioned 48-block traversal gate is complete.** This remains a diagnostic, not end-to-end generation: initial video/audio latent tokens and video/audio/AV timestep modulation inputs are still synthetic.
- Next project gate, following the roadmap: run the existing VAE metadata inspector before creating production initial T2V latents. Command: `python debugging\\inspect_vae_metadata.py`. This is metadata-only; it must not instantiate/load either VAE or allocate CUDA memory. Preserve the Video VAE FP32 compute policy and do not run the current full-resident Audio VAE inference path on the 4 GB GPU.
- Do not start sampler, generation pipeline, or UI until the VAE metadata/latent-shape gate and remaining real input/timestep integration requirements are resolved.


### 2026-12-13 — VAE metadata PASS and Audio VAE residency redesign
- User ran `debugging/inspect_vae_metadata.py`; both checkpoint metadata inventories passed without model construction, tensor payload loading, or CUDA allocation.
- Video checkpoint: 170 BF16 tensors, 1,452,212,450 estimated stored bytes; 84 encoder, 84 decoder, and 2 statistics tensors. Config confirms 128 latent channels, 3D causal autoencoder, spatial compression 32x32, temporal compression 8, scaling factor 1.0, and no quant convolution.
- Audio checkpoint: 1,329 BF16 tensors, 364,666,868 estimated stored bytes; 102 audio-autoencoder and 1,227 vocoder tensors. Config confirms stereo, 16 kHz, 64 mel bins, hop 160, 8 latent channels, latent frequency width 16, and latent downsample factor 4. Vocoder/BWE output rate is 48 kHz.
- Existing Video VAE runtime was audited: checkpoint/model weights remain CPU-resident; encoder OR decoder is staged independently to CUDA; GTX 1650 (SM75) compute dtype remains FP32. Decode contract is latent `[B,128,T,H,W]` to frames `T*8-7`, spatial scale 32, returned CPU `[B,T,H,W,3]`. Do not change its precision or normalization behavior.
- Existing Audio VAE runtime was unsafe for this target because it moved the complete autoencoder and vocoder to CUDA in FP32. Reworked `VAE/standalone_audio_vae/runtime.py`: stream checkpoint tensors directly into CPU model parameters (avoids a duplicate full FP32 state dict); keep weights CPU-resident; stage only autoencoder for encode/latent denormalization/mel decode; offload it before staging vocoder; offload vocoder after waveform decode. Audio compute remains FP32 and the 4096-sample centered input crop is preserved.
- Added `debugging/test_audio_vae_decode.py`. It uses real checkpoint weights and the 73-frame/24-FPS geometry's 76-token audio latent shape `[1,8,76,16]`, then verifies finite waveform output, 48 kHz output rate, and that both components are back on CPU after decode. Local GPU validation is pending.
- Next: run `debugging/test_audio_vae_decode.py` from PyCharm. Do not run the complete 20-second audio decode until the 3.04-second staged-residency smoke test passes. Then validate the Video VAE decode path at the 73-frame/512x288 geometry without changing FP32 compute.
- No sampler or generation integration yet; initial latent creation and transformer position/timestep/AdaLN inputs remain to be wired and validated.

### 2026-12-13 — Audio VAE staged decode PASS
- User ran `debugging/test_audio_vae_decode.py` against the real `ltx-2.3-22b-distilled_audio_vae.safetensors` checkpoint on the GTX 1650.
- Real latent input: `[1,8,76,16]`; output waveform: `[1,2,144480]`, finite, 48 kHz.
- All 1,329 checkpoint tensors were loaded to CPU; autoencoder/vocoder components were offloaded after decode.
- Peak CUDA allocated/reserved: 1,157,130,240 / 1,222,639,616 bytes; post-decode allocated/reserved: 9,830,400 / 52,428,800 bytes.
- Audio staged-decode validation is complete for the 3.04-second geometry. This validates the component runtime, not yet the full five-stage orchestration or non-overlap between separate model runtimes.
- Next: validate the real Video VAE decode at 73 frames, 24 FPS, 512x288 using `debugging/test_video_vae_decode.py`. Keep FP32 compute on SM75; do not change Video VAE precision or normalization.


## HARD RESOURCE LIFECYCLE — STRICTLY SEQUENTIAL COMPONENT RESIDENCY

**Heavyweight model components must NEVER overlap in residency.** This is an architectural invariant, not a best-effort memory optimization. A stage may not begin loading until the previous stage has completed, released its model/runtime, and passed its unload checks.

Required generation lifecycle, in this exact order:

1. **VAE encoding:** load the required Video VAE and Audio VAE for encoding; encode inputs; fully unload both VAEs before proceeding.
2. **Gemma conditioning:** load `llama_cpp_python` and Gemma; generate the prompt features and connector conditioning; release Gemma/model resources and fully unload `llama_cpp_python` before proceeding.
3. **Transformer sampling:** load the transformer and only its sampling dependencies; perform sampling; offload/release the transformer and its sampling resources before proceeding.
4. **Video decode:** load the Video VAE alone; decode video latents; fully offload/release the Video VAE.
5. **Audio decode:** load the Audio VAE alone; decode audio latents; fully offload/release the Audio VAE.

Enforcement requirements:
- No Gemma/llama.cpp runtime may coexist with transformer loading or execution.
- No Video VAE or Audio VAE may coexist with Gemma/llama.cpp or transformer loading/execution.
- Video VAE and Audio VAE must not overlap during their decode stages.
- The two VAEs may both be present only in the explicitly defined VAE-encoding stage; unload both before Gemma conditioning.
- CPU-resident heavyweight model weights count as resident: merely moving weights to CPU is not an unload. Destroy model objects, release readers/mappings/runtime handles, collect references, and verify the stage is closed before the next model loads.
- Small required data products may cross stage boundaries in CPU RAM: encoded/decoded latents, prompt-conditioning tensors, masks, and other compact state. These are not permission to retain heavyweight model objects, checkpoint state dictionaries, or runtime handles.
- Each stage must expose a clear load → execute → unload boundary and report component residency, process RAM, CUDA allocated/reserved memory, and cleanup status. Fail closed if a previous stage remains resident.
- Avoid hidden imports that initialize a later stage's heavyweight runtime early. In particular, keep `llama_cpp_python` isolated to the conditioning stage and avoid importing transformer/VAE runtime modules in a way that constructs or retains their model weights prematurely.
- A future orchestrator must enforce the order above; independent component tests validate each component but do not, by themselves, prove whole-pipeline non-overlap.

This rule takes precedence over convenience, caching, and throughput. Do not keep a model loaded "for the next stage".

### 2026-12-13 — Video VAE staged decode PASS
- User ran `debugging/test_video_vae_decode.py` against the real `ltx-2.3-22b-distilled_video_vae.safetensors` checkpoint on the GTX 1650.
- Real latent input: `[1,128,10,9,16]`; decoded output exactly `[1,73,288,512,3]`; output finite.
- All 170 checkpoint tensors were CPU-resident; Video VAE decoder was offloaded after decode; `close()` returned CUDA allocated and reserved memory to 0 bytes.
- Compute dtype remained FP32, as required for SM75.
- Peak CUDA allocated/reserved: 3,199,395,328 / 3,755,999,232 bytes; elapsed 16.206 seconds.
- Process RSS after decode: 4,278,304,768 bytes; available system RAM after decode: 2,280,505,344 bytes. RAM pressure is significant and must be monitored during later stages.
- Both real-checkpoint VAE decode paths now pass their staged-component tests. This does not yet prove full pipeline stage orchestration or strict cross-stage non-overlap.
- Next gate: integrate real initial video/audio noise latents, patchification/projections, production RoPE position grids, and real timestep/AdaLN modulation into the paired-stream transformer diagnostic. The current conditioned 48-block test still uses synthetic latent activations and timestep modulation. Preserve all existing precision, streaming, and memory policies; no sampler/UI yet.

### 2026-12-13 — Real T2V transformer input-preparation diagnostic added
- Added `debugging/test_transformer_input_preparation.py`. This is a transformer-stage-only test: it does not load Gemma/llama.cpp, either VAE, or transformer blocks.
- Uses checkpoint metadata to derive the 73-frame / 24-FPS / 512x288 latent geometry, allocates real-shaped unit Gaussian FP16 video/audio noise, and executes the real GGUF input projections.
- Builds production video self-attention 3-axis RoPE, audio self-attention 1-axis RoPE, and separate video/audio AV temporal RoPE bounds at the production token counts (1,440 video; 76 audio).
- Executes all eight real GGUF timestep/AdaLN MLP paths with deliberately distinct test sigmas (video 0.35, audio 0.65), using the actual checkpoint timestep multipliers. These are test inputs only, not a fixed sampler schedule.
- Validates full-denoise-mask timestep routing, modality-specific prompt sigma routing, AV receiving-modality scale/shift routing, opposite-modality AV gate routing, and combination with block-0 learned modulation tables.
- No sampler or block execution is introduced. This isolates production input preparation before wiring the outputs into the paired-stream block loop.
- **Next local gate:** run `python debugging\\test_transformer_input_preparation.py` after pulling the latest `main`; return the single compact JSON result. Review any failure before extending the paired-stream diagnostic.


### Reusable pipeline design constraint
The future reusable `video_pipeline` must preserve the strict five-stage non-overlapping residency lifecycle above and expose progress callbacks during transformer sampling at each **(sampler step, transformer block)** pair. See `TODO.md` for the implementation and validation requirements.


### 2026-12-13 — Both standalone VAE decode paths validated
- Audio VAE real-checkpoint staged decode passed: latent [1,8,76,16] → finite waveform [1,2,144480] at 48 kHz; 1,329 tensors loaded; autoencoder/vocoder offloaded; peak CUDA allocated/reserved 1,157,130,240 / 1,222,639,616 bytes; post-cleanup 9,830,400 / 52,428,800 bytes.
- Video VAE real-checkpoint staged decode passed: latent [1,128,10,9,16] → finite video [1,73,288,512,3]; 170 tensors loaded; decoder offloaded; FP32 compute retained; peak CUDA allocated/reserved 3,199,395,328 / 3,755,999,232 bytes; cleanup 0 / 0; elapsed 16.206 seconds.
- These are component-level decode passes only. They do not validate orchestration-level non-overlap across all five pipeline stages.


### 2026-12-13 — Real T2V transformer input preparation PASS
- User ran `debugging/test_transformer_input_preparation.py` on the GTX 1650 using real GGUF weights. PASS.
- Production diagnostic geometry: video latent [1,128,10,9,16] → 1,440 tokens / hidden [1,1440,4096]; audio latent [1,8,76,16] → 76 tokens / hidden [1,76,2048]. Initial Gaussian FP16 noise was finite with standard deviations 0.99951 (video) and 0.99614 (audio).
- Production position tensors passed: video self grid/RoPE [1,3,1440,2] / [1,32,1440,64]; audio bounds/RoPE [1,1,76,2] / [1,32,76,32]; video cross bounds/RoPE [1,1,1440,2] / [1,32,1440,32], 24 FPS.
- All eight real timestep/AdaLN paths passed with finite outputs; tested sigma probes 0.35 (video) and 0.65 (audio), real 1000 timestep multipliers, full-denoise mask, modality-specific prompt paths, AV scale/shift and opposite-modality gates, and learned block-table combination. Sigma values are routing probes, not a production schedule.
- Real GGUF input projections passed; output geometry and all positions/modulation finite. Peak CUDA allocated/reserved 343,000,576 / 419,430,400 bytes; cleanup 9,568,256 / 23,068,672 bytes; process RSS 1,060,843,520 bytes; available system RAM 5,799,034,880 bytes; elapsed 3.232 seconds.
- This validates input preparation only; no transformer block forward or denoising step was executed. Gemma and both VAEs were not loaded by this transformer-stage diagnostic.
- **Next gate:** integrate these real prepared video/audio tokens, production RoPE tensors, and timestep/AdaLN outputs into the existing conditioned paired-stream block diagnostic. Preserve the strict non-overlapping residency rule; use synthetic prompt contexts only if explicitly identified, and keep any still-unvalidated inputs clearly marked. Do not add a sampler or UI yet.


### 2026-12-13 — Production-input paired-block integration diagnostic added
- Added `debugging/test_real_input_conditioned_paired_blocks.py` to join the independently validated real T2V input preparation, real Gemma conditioning, and real paired-stream transformer block operations.
- The Gemma/conditioning stage runs in a short-lived spawned child process. It returns only CPU conditioning tensors; the child exits before the parent opens the transformer GGUF reader. This prevents the `llama_cpp_python` runtime and transformer reader/model stage from overlapping in the parent process. The conditioning reader is opened internally only for connector weights and is released when the child exits.
- The transformer stage then creates checkpoint-derived 73-frame / 512x288 video and audio Gaussian latents, executes real GGUF input projections, constructs production video/audio/AV RoPE, and runs all eight real timestep/AdaLN paths.
- Integrated block execution uses real video/audio hidden tokens, real Gemma/projection/connector text contexts, real main timestep modulation, real prompt AdaLN outputs combined with each block's learned prompt tables, real AV scale/shift and opposite-modality gates, and production position grids. The shared block executor retains synthetic prompt-AdaLN behavior only when optional prompt modulation inputs are omitted by older diagnostics.
- The initial pilot used representative blocks 0, 24 and 47 at full diagnostic geometry. It checked finite outputs, block-weight release at every boundary, VRAM safety margin, working-set trimming, and final CUDA cleanup. The user-run result is recorded below.
- This diagnostic is not a sampler or denoising step. The sigma values (video 0.35 / audio 0.65) remain routing probes, not a production schedule.
- The diagnostic has since been updated to default to all 48 blocks, retaining `--blocks` for focused subsets. The next local gate is the full traversal described in the latest entry.


### 2026-12-13 — Real production-input, real-conditioned representative blocks PASS
- User ran `debugging/test_real_input_conditioned_paired_blocks.py` on the GTX 1650 4GB.
- Isolated Gemma conditioning passed: context [1,1024,6144], boolean mask [1,1024], finite/all-valid; child exited before transformer GGUF reader open; `llama_cpp` absent in the transformer process.
- Production geometry: video latent [1,128,10,9,16] / 1,440 tokens / hidden [1,1440,4096]; audio latent [1,8,76,16] / 76 tokens / hidden [1,76,2048]; 512x288 at 24 FPS.
- Real Gaussian latents, input projections, video/audio self-RoPE, video cross-RoPE, all eight real AdaLN paths, real Gemma/projection/connector context, real prompt AdaLN and real GGUF paired-block weights were used.
- Representative blocks 0, 24 and 47 all completed; outputs finite; per-block GPU weights released.
- CUDA: baseline allocated 53,634,560 bytes; peak allocated/reserved 306,931,200 / 421,527,552 bytes; minimum free 3,016,491,008 bytes; post-cleanup allocated/reserved 9,568,256 / 23,068,672 bytes.
- Process RSS 123,772,928 bytes; system available RAM 7,054,442,496 bytes; elapsed 72.109 seconds.
- Test sigma probes (video 0.35, audio 0.65) are still routing probes, not a production denoising schedule. This test is not a sampler or denoising step.
- Updated this diagnostic to default to all 48 blocks, retain `--blocks` for focused subsets, and emit one compact JSON progress event to stderr every six blocks (plus final block). The full traversal is the next local validation gate.


### 2026-12-13 — Real production-input, real-conditioned full 48-block traversal PASS
- User ran the updated `debugging/test_real_input_conditioned_paired_blocks.py` with its default all-48-block selection on the GTX 1650.
- All 48 real paired transformer blocks completed in order using production 512x288 / 73-frame / 24-FPS geometry, Gaussian video/audio latent inputs, real GGUF input projections, production RoPE, all eight real AdaLN paths, real Gemma/projection/connector contexts, and real block weights.
- Outputs were finite with shapes video [1,1440,4096] and audio [1,76,2048]. Per-block GPU weight release passed.
- Conditioning remained isolated: Gemma child exited before the transformer reader opened; `llama_cpp` was absent from the transformer process.
- CUDA baseline allocated 53,634,560 bytes; peak allocated/reserved 306,931,200 / 421,527,552 bytes; minimum free VRAM 3,016,491,008 bytes; cleanup allocated/reserved 9,568,256 / 23,068,672 bytes.
- Process RSS 123,097,088 bytes; system available RAM 7,285,452,800 bytes; elapsed 284.579 seconds.
- **Important scope:** this is a complete 48-block transformer-stack traversal, but still not a denoising step. The final output heads, velocity-to-x0 conversion, and sigma-to-sigma latent updates have not yet executed. The distinct sigma values 0.35 / 0.65 remain test probes only.
- Upstream Lightricks source review confirms LTX-2.3 distilled uses the fixed 8-step schedule [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0], with one conditioned transformer call per step and no CFG. Its sampler is ordinary Euler; the upstream distilled-pipeline switch to ancestral Euler is version-gated to LTX-2.5+.
- Upstream model contract: final velocity outputs are converted per modality to x0 using x0 = sample - sigma * velocity. Euler then updates sample by velocity_to_x0 * (sigma_next - sigma) / sigma, equivalently sample + ((sample - x0) / sigma) * (sigma_next - sigma). Video and audio are updated jointly from their respective x0 predictions.
- Added `debugging/inspect_transformer_output_head.py` to inventory the exact real GGUF final-head tensors and their metadata before implementing the first real denoising-step diagnostic. It performs metadata-only inspection; no dequantization, CUDA allocation, or writes.
- **Next local gate:** run `python debugging\\inspect_transformer_output_head.py` and return its single compact JSON result. Use the exact discovered GGUF head names, shapes, and quantization types to implement and validate the output heads before adding the Euler update. No full pipeline/UI yet.


### 2026-12-13 — Real GGUF output-head contract diagnostic added
- User supplied the metadata-only output-head inventory. Confirmed global video tensors: `scale_shift_table` [2,4096], `proj_out.weight` [128,4096], `proj_out.bias` [128]; audio equivalents: `audio_scale_shift_table` [2,2048], `audio_proj_out.weight` [128,2048], `audio_proj_out.bias` [128]. All are F32.
- Upstream Lightricks output path confirmed: `embedded_timestep = timestep_embedding.per_token_embedding()`; `scale_shift_values = scale_shift_table + embedded_timestep[:, :, None]`; row 0 is shift and row 1 is scale; apply non-affine LayerNorm, then `x * (1 + scale) + shift`, then linear projection. The output timestep embedding is the timestep embedder's `linear_2` result BEFORE the extra SiLU used to create the 9-way block modulation.
- Added `debugging/test_real_gguf_output_heads_euler.py`: uses real F32 GGUF timestep-embedding and video/audio output-head weights, synthetic hidden states, checks velocity shapes/finiteness, and validates one Euler update at canonical first interval sigma 1.0 -> 0.99375. This is explicitly an isolated output-head contract test, not a full transformer denoising step. It loads no transformer blocks, Gemma, or VAE and writes no intermediate files.
- Next local gate: run `python debugging\\test_real_gguf_output_heads_euler.py`. If it passes, integrate the same verified output head with the real 48-block traversal and retained real initial video/audio samples to validate the first genuine joint denoising step.


### 2026-12-13 — First real joint denoising-step diagnostic ready
- Extended `debugging/test_real_input_conditioned_paired_blocks.py` beyond the prior 48-block traversal. It now retains the original Gaussian video/audio latent samples, traverses the real 48 paired blocks using real isolated Gemma conditioning and production input projections/RoPE/AdaLN, then applies the real global video/audio output heads.
- Output timestep embeddings are computed from each modality's real `linear_1` and `linear_2` tensors, preserving the raw `linear_2` output before the extra SiLU used by the 9-way block modulation. Global F32 output tables/projections are used; row 0 is shift, row 1 scale; non-affine LayerNorm uses checkpoint `norm_eps` (fallback 1e-6).
- Video and audio output tokens are unpatchified back to the exact initial latent geometries. The script then computes `x0 = sample - sigma * velocity` and the joint Euler update for the canonical first interval `1.0 -> 0.99375`. It asserts both updated modalities are finite and changed. CFG remains disabled.
- This is now the first real denoising-step gate, not a synthetic-hidden output-head smoke test. The previous standalone `debugging/test_real_gguf_output_heads_euler.py` remains a quick isolated contract check. The extended 48-block test has not yet been run by the user; runtime is expected to be around the prior 4m45s traversal plus modest output-head overhead.
- Local command: `python debugging\\test_real_input_conditioned_paired_blocks.py`. Expect compact block progress on stderr and one final JSON result on stdout. No VAE decode, audio decode, pipeline, or UI is started.


### 2026-12-13 — Real first joint denoising step PASS; multi-step sampler diagnostic added
- User ran the full real-input/real-conditioned 48-block diagnostic through the actual global video/audio output heads and first Euler update. PASS at 512x288 / 73 frames / 24 FPS. Both real velocity outputs had the exact production latent shapes and both modalities changed finitely at sigma 1.0 -> 0.99375. All 48 blocks completed in 281.385 seconds.
- Real Gemma conditioning ran in its isolated child, which exited before the transformer reader opened. CUDA peak allocated/reserved 307,331,584 / 421,527,552 bytes; minimum free VRAM 3,016,491,008 bytes; cleanup allocated/reserved 9,568,256 / 23,068,672 bytes. Process RSS 130,633,728 bytes; system available RAM 9,082,490,880 bytes.
- Extended the diagnostic to re-project the current video/audio latent pair at every sigma, recompute all eight sigma-dependent AdaLN paths and both output timestep embeddings, execute all selected real blocks, run both real output heads, and perform a joint Euler update at each interval. The transformer GGUF mapping remains available across steps; Gemma runtime remains unloaded. No VAE or files are loaded/written.
- Default is the exact canonical 8-step schedule: [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]. For arbitrary positive step counts, the diagnostic piecewise-linearly resamples the canonical schedule over the same endpoints; this is an explicitly defined extension, not an upstream-published schedule. No upper cap is applied; non-positive values are rejected.
- Added `--steps` (default 8), per-(step,block) progress counts, and compact per-step finite/update/checksum summaries. Added checkpoint-free `debugging/test_distilled_sigma_schedule.py` for 1, 2, 8, 20, 21, 40 and 100 steps plus rejection of non-positive counts.
- **Next gates:** first run the fast schedule test, then run the real diagnostic with `--steps 2` to validate re-projection and a second sequential update before committing to the longer full 8-step run. Estimated runtime is about 9–10 minutes for 2 steps and about 37–40 minutes for 8 steps on the GTX 1650, based on the measured one-step runtime.


### 2026-12-13 — Configurable short sampler diagnostic
- The checkpoint-free sigma schedule test passed for 1, 2, 8, 20, 21, 40 and 100 steps; exact canonical eight-step values and non-positive rejection passed.
- Updated `debugging/test_real_input_conditioned_paired_blocks.py` to use the editable top-level `TEST_STEPS = 2` setting instead of a `--steps` command-line argument. Set this value to any integer from 2 through 8 before running; the script rejects values outside that range. The default diagnostic now runs 2 steps (96 block-step pairs), rather than the full 8-step/384-pair schedule.
- The underlying `make_sigma_schedule()` remains reusable for arbitrary positive counts; the 2–8 restriction applies only to this convenient real-checkpoint diagnostic setting. Choosing 8 executes the exact canonical schedule.
- User requested no extra `py_compile` command; local instructions should contain only the actual diagnostic command. The current GitHub-hosted edit has not yet been executed against the local checkpoints.


### 2026-12-14 — Local Flask Studio added

- Added a localhost-only Flask development interface at app.py, with independent templates/index.html, static/css/app.css, and static/js/app.js assets. The visual design uses a dark graphite/green palette, a wide split workspace, and dedicated live-activity/result areas rather than a default centered form.
- The browser exposes prompt entry and a 2–8 step selector. Flask passes the selected count through LITE_VIDEO_TEST_STEPS; direct diagnostic runs retain the editable TEST_STEPS = 2 default.
- The activity monitor polls the local status endpoint and displays the diagnostic's per-six-block progress events, completed block-step pairs, step count, elapsed time, and final status. Stop terminates the subprocess tree (including the isolated conditioning child on Windows).
- The current backend intentionally launches debugging/test_real_input_conditioned_paired_blocks.py. This is a sampler diagnostic, not a complete generation pipeline: it validates and then releases final latents; it does not run either VAE decoder or write a video/audio artifact. The UI states this limitation.
- Flask is an optional UI dependency in requirements-ui.txt; model/runtime dependencies remain unchanged. Server binds to 127.0.0.1:7860 only.
- Local validation remains pending: install the optional UI requirement, launch Flask, and run a 2-step browser job. The next engineering gate is still reusable pipeline integration plus strict sequential Video VAE then Audio VAE decode.

### 2026-12-14 — I2V reference-image VAE roundtrip PASS

- User confirmed that standalone Video VAE image encode → decode roundtrip works for a reference image.
- This validates the existing image-compatible VAE path as a starting point; it does not yet validate I2V preprocessing or transformer image conditioning.
- Next isolated gate: convert the original image to RGB; resize the complete image with `scalerack_magic_kernel_sharp(version=2021)` using an aspect-ratio-preserving cover scale; center-crop to the exact requested width and height; then encode that final crop with the Video VAE.
- Keep resize, crop, and encode as separately inspectable stages. Do not stretch, letterbox, crop before resize, or change the working T2V path.
- The Scalerack implementation/import source must be identified in the current project environment before writing the test; do not silently substitute another resampler.

### 2026-12-14 — I2V Scalerack resize/crop/encode diagnostic added

- Confirmed the package API from Scalerack's PyPI documentation: `import scalerack`, then `scalerack.magic_kernel_sharp(image, width=..., height=..., version=2021)`. The package preserves Pillow image input/output formats. Dependency is isolated in `requirements-debug-i2v.txt` (`scalerack>=0.3.1,<0.4.0`).
- Added `debugging/test_i2v_resize_crop_encode.py`. It opens the supplied source image, converts to RGB, computes integer cover dimensions without stretching, resizes the full image with Magic Kernel Sharp 2021, center-crops to the requested exact dimensions, converts the crop to the Video VAE's B,H,W,C float32 [0,1] input, and encodes with the existing standalone Video VAE.
- The test requires width and height to be multiples of 32 so the VAE's internal 32-pixel input crop cannot silently alter the requested image geometry. It checks the encoded [1,128,1,H/32,W/32] latent geometry, finite values, and encoder CPU offload, then closes the VAE.
- No crop image or latent intermediates are written to disk. No T2V or production engine files are changed.
- Local execution is pending. Run from the repository root: `python debugging\\test_i2v_resize_crop_encode.py "C:\\path\\to\\reference.png" --width 512 --height 288`.


### 2026-12-14 — I2V official conditioning + sampler diagnostic added

- Checked the official Lightricks LTX-2 pipeline and core sources. A frame-0 still uses `VideoConditionByLatentIndex(latent_idx=0, strength=1.0)`; the image latent is written into the clean latent sequence and its denoise mask is set to zero. The denoising mask produces per-token timestep zero for the conditioned tokens and the active sigma for generated tokens. The official sampler converts velocity to x0 with per-token sigma, then applies `post_process_latent(denoised, denoise_mask, clean_latent)` before the Euler update.
- Added `debugging/test_i2v_conditioning_sampler.py`. It reuses the verified Scalerack/center-crop/Video-VAE encode path, then runs the real Gemma + connector conditioning in an isolated child process and the actual GGUF paired video/audio transformer blocks. Video main AdaLN, AV cross scale/shift AdaLN, and output-head timestep embeddings use zero timestep for the first latent's tokens; prompt AdaLN and cross-modal gates retain modality-level sigma, matching the official preprocessors. The first latent is checked for exact equality with the encoded image after every sampler step.
- Defaults: 512x288, 73 frames, 24 FPS, 2 steps, all 48 GGUF blocks. Progress is emitted per block to stderr; final result is compact JSON. It does not decode media or write intermediate images/latents.
- This is strictly a debugging diagnostic. No `app.py`, production engine, or T2V sampler files were changed. Local GPU execution remains pending.
- Run from repository root: `python debugging\\test_i2v_conditioning_sampler.py "C:\\Users\\User\\PycharmProjects\\WAN_VIDEO\\frames\\Testing\\start_frame.png" --width 512 --height 288 --frames 73 --fps 24 --steps 2`.


### 2026-12-14 — Studio and image-to-video validation completed

- User has run the local Studio with the configured model assets and confirmed UI-triggered generation produces playable video with audio.
- The real T2V path has produced a 448×224, 73-frame result in 2 steps, completing in 8 minutes 33 seconds; the user confirmed the audio/video synchronization was excellent.
- The separate I2V path has been validated with the real reference image. Scalerack Magic Kernel Sharp v2021 cover-resize plus center-crop preprocessing is retained; the user confirmed the resulting video was excellent.
- I2V remains a separate path selected when an image is supplied. The established T2V path remains unchanged.
- These are user-run local results. Do not represent the GTX 1650 runs as independently reproduced in the remote development environment.


## LoRA implementation — reusable pipeline API (2026-12-14)

- User requested LoRA support in the reusable T2V/I2V pipeline API, not a legacy CLI fallback.
- The configured local adapter path is `management.settings.LORA` (`models/loras/sulphur_experimental_lora_v1_r1024_fro0.9.safetensors`). The adapter bytes are local to the user's Windows machine and are not accessible in the remote GitHub editing environment.
- The generation path streams each GGUF projection independently through `pipelines.runtime.video_attn1.linear_from_gguf`. `ProjectionTensors` carries adapter context without adding pseudo-entries to the GGUF tensor maps. The shared `execute_block` wraps all six attention modules and both FFNs for T2V and I2V.
- `pipelines.runtime.lora.LoRAStore` opens the adapter with `safetensors.safe_open` and reads only tensor shapes at initialization. It materializes only the active projection's A/B factors, stages those factors for the current linear operation, applies `B(A(x)) * (alpha / rank) * user_scale`, and releases the factors. No full adapter merge or full-transformer GPU load occurs. The per-block VRAM guard includes the largest A/B pair in addition to the largest GGUF projection.
- Prior LoRA diagnostic work is already complete on this same repository: `debugging/test_lora.py` validated 3,168 BF16 tensors, 1,056 complete A/B module pairs across all 48 transformer blocks (22 targets per block), and 1,056/1,056 exact GGUF target/shape matches. Adapter keys use `diffusion_model.transformer_blocks.<block>.<projection>.lora_A.weight`, `.lora_B.weight`, and `.alpha`. Ranks vary from 1 to 359; apply each module's `delta = B @ A * (alpha / rank)`, never a fixed global rank. The prior CPU diagnostic also exercised a real Q4_K projection and one complete 22-projection block with finite outputs. These results are the source of truth; do not ask the user to re-inspect the adapter.
- The adapter is optional and remains disabled by default. Preserve the existing no-LoRA execution path.
- GTX 1650 4GB constraint remains central: adapter matrices should be CPU-resident and only the active projection's A/B factors should be staged for the projection operation, then released. Do not merge adapters into the GGUF or load all adapter weights onto CUDA.
- The existing Studio LoRA checkbox and strength control now pass the configured adapter path and scale into either reusable pipeline. The adapter remains opt-in and disabled by default. The app checks that the configured file exists before queueing.

- Correction: the first draft added a redundant `debugging/inspect_lora.py` handoff. It has been removed; the adapter inventory and GGUF mapping were already validated in earlier commits. No local re-inspection is needed.


### 2026-12-15 — Studio console progress ownership

- The reusable T2V/I2V APIs now forward structured progress events only through their supplied callbacks; the _ProgressCapture classes no longer print stage or sampling percentages unconditionally.
- beta_app.py::_progress(job_id, event) is the owner of beta Studio console logging. It logs stage transitions and per-block sampling details (step, block, completed block-step pairs, percentage, elapsed time) with app.logger.info while continuing to update the UI job state under the existing lock.
- Standalone callers can now choose their own output format in their callback without duplicate [T2V] / [I2V] console lines. Non-JSON stderr diagnostics remain forwarded by the capture layer.
- Remote code changes were pushed to branch lite_sulphur2_video. A local Windows Studio run is still required to verify the console output end-to-end.


### 2026-12-15 — I2V sampling progress metadata parity

- Fixed `pipelines/runtime/i2v_core.py` to emit the same block-progress fields as the working T2V sampler: `completed_blocks`, `total_blocks`, and `last_block`, alongside block-step totals, memory statistics, and elapsed time.
- The beta Studio logger reads those three fields to display the current block and its position as `(n/48)`. Their absence in I2V caused the displayed `(?/?)` even though the sampler was reporting the step and completed block-step pairs correctly.
- Code pushed to `lite_sulphur2_video`: `7d51083d4821a5f2834cb8065d31afbce20f35ce`.
- Local Windows I2V run is pending; verify that the block position now displays `(1/48)` and increments through the run.


## LoRA stacking — initial implementation (2026-12-15)

- Dedicated branch: `sulphur-2-dev`. The existing single-adapter `LoRAStore` path was retained.
- Added `LoRAStack`: opens an ordered list of adapters, validates per-adapter strengths, and applies each adapter's `B(A(x)) * (alpha / rank) * strength` delta sequentially to the projection output. This is additive for adapters targeting the same projection and naturally combines adapters targeting different projections.
- Adapter factors remain projection-scoped. Adapters are not merged into the GGUF, and factors are staged/released per adapter rather than loading the entire stack onto CUDA.
- T2V and I2V runtime paths now accept a single path or a list of paths. Result metadata reports adapter count and total adapter module count.
- Added `temp_tests/lora_stack_tests.py`, a CPU-only temporary-safetensors test for same-target addition, different targets, per-adapter strengths, single-adapter compatibility, duplicate-path rejection, scale-count validation, and handle cleanup.
- Removed the obsolete `temp_tests/test_transformer.py`; the empty `temp_tests` directory is thereby removed from the branch.
- User ran `python temp_tests\\lora_stack_tests.py` on Windows — PASS (2026-12-15). Compact JSON: `status=ok`, `check_count=8`, all eight checks true, `adapter_count=2`, `cuda_used=false`, `full_transformer_loaded=false`, `temporary_files_only=true`.
- This validates the stack's synthetic CPU arithmetic, validation, and handle cleanup. It does not yet validate real adapter files against the Sulphur GGUF or CUDA generation. Next gate: two real adapters in short T2V and I2V jobs.


## 2026-12-16 — First ComfyUI conditioning node
- Added conditioning/comfy_node.py and registered Sulphur 2 Text Conditioning from root nodes.py.
- Inputs: multiline prompt. Outputs: ComfyUI CONDITIONING plus a STRING diagnostics value suitable for Preview as Text.
- The user selects all three model assets through ComfyUI dropdowns: Gemma GGUF from models/text_encoders, aggregate connector projection safetensors from models/clip, and the Sulphur 2 GGUF connector-weight source from models/diffusion_models. The node discovers files through ComfyUI folder_paths; no absolute model paths are read from management/settings.py. GEMMA_N_GPU_LAYERS remains a runtime tuning setting. Gemma encoding and connector execution run in a spawned worker; only CPU conditioning tensors return and the worker exits before downstream sampling.
- ComfyUI owns prompt caching. IS_CHANGED additionally fingerprints the configured model assets by path, size, and modification time; sampler settings are not inputs to this node.
- Updated the conditioning module's settings import to work when loaded as a ComfyUI package.
- Not yet locally tested. In particular, the configured Sulphur 2 GGUF must be verified to contain connector tensors compatible with the existing 2.3 aggregate projection/connector implementation. Do not treat registration or static review as a successful real conditioning run.


### 2026-12-16 — ComfyUI optional settings import fix
- Startup traceback showed `ImportError: cannot import name 'local_settings'` while loading `management/settings.py`; the optional local override file is not present in a clean checkout.
- Cause: Python's relative `from . import local_settings` raised ImportError for the absent submodule, so the existing ModuleNotFoundError-only handler did not catch it.
- Fix: use `importlib.import_module(f"{__package__}.local_settings")`. Ignore only ModuleNotFoundError whose `name` exactly matches the optional module; propagate missing dependencies raised from inside that module.
- Focused isolated-package test passed with both local_settings absent (defaults retained) and present (override loaded).
- Code commit: `79b083843a32ac6837c5ef5e4f38260bbd9301a9`. Documentation commit for TODO: `f12b0be5799ad6f9ce34b5aaebcc91c2a40f1eb7`.
- Remaining validation: user must pull/restart ComfyUI and confirm node registration. Real Sulphur 2 conditioning compatibility remains unverified.


### 2026-12-16 — ComfyUI connector dropdown lookup correction
- Review of the user's report that the node did nothing exposed a concrete path-discovery bug: the connector projection is stored under `models/clip`, but the node queried ComfyUI's `text_encoders` folder registry and then filtered for a root named `clip`. That combination cannot discover the normal `models/clip` directory.
- Corrected connector discovery and selected-path resolution to use ComfyUI's `clip` folder registry. Gemma remains under `text_encoders`; the Sulphur GGUF remains under `diffusion_models`.
- This is a targeted folder-registration fix. It does not establish local ComfyUI execution; the user must pull, restart, and verify the connector dropdown and diagnostics output.
- Important distinction: the existing standalone Sulphur 2 engine has previously passed real Gemma capture, aggregate projection, and Sulphur GGUF connector execution (recorded in `SULPHUR2.md`). The ComfyUI node still needs its own end-to-end validation.


### ComfyUI conditioning worker import failure — corrected (2026-12-16)
- User's traceback proved that Windows `multiprocessing` with `spawn` re-executed ComfyUI `main.py` in the child. That reloaded unrelated custom nodes and failed in `comfyui-gguf-reboot` on a relative import.
- Removed multiprocessing from the ComfyUI node. It now starts `conditioning/worker.py` directly with the active Python executable, sends a small JSON request over stdin, and receives CPU conditioning tensors over stdout. The worker adds the custom-node root to `sys.path` and imports only the standalone conditioning package; it never imports or reruns ComfyUI `main.py`.
- Gemma/llama.cpp remains isolated and exits before downstream sampling. Errors use compact structured payloads; no model weights or intermediate files are written.
- Code commits: `6276712` (subprocess parent), `f3f248e` (worker entry point), plus the framing-marker correction.
- Static validation only; real Windows ComfyUI execution remains the acceptance test.


### Gemma empty layer-capture regression — corrected (2026-12-16)
- User's ComfyUI run reached the isolated conditioning worker but Gemma capture returned `(49, 0, 0)` instead of the expected `(49, 49, 3840)` for a 49-token prompt.
- The installed llama.cpp Gemma3 capture API exposes only the most recent decode batch. The earlier change that raised `n_batch` to the full 512-token context window is not reliable with this build and can produce an empty capture.
- Corrected `conditioning/conditioning_v23.py` to retain the known-good configured batch size (256) and explicitly call `llm.eval()` / capture / copy for each token chunk, concatenating captured hidden states in prompt order. This also supports prompts longer than 256 without silently discarding earlier batches.
- Code commit: `d622c6b`.
- Not yet validated on the user's Windows machine. Next run should use the same ComfyUI prompt; expected diagnostics are a finite conditioning tensor, not another capture-shape exception.


## Gemma model directory correction (2026-12-16)

- Gemma GGUF is stored under `ComfyUI/models/clip/` (`management/settings.py`: `GEMMA_GGUF = MODEL_ROOT / "clip" / "gemma-3-12b-it-Q3_K_S.gguf"`).
- Corrected the ComfyUI node dropdown, model resolver, and cache fingerprint lookup to discover Gemma from the `clip` model directory, not `text_encoders`.
- The earlier batch-size diagnosis was not established by the reported path failure and is not the cause of this correction.
- Local Windows/ComfyUI validation is still required.


## Gemma batch-size setting restored (2026-12-16)

- Restored `GEMMA_N_BATCH = 512` in `management/settings.py`, as requested. The previous reduction to 256 was based on an unverified diagnosis and is reverted.
- Kept the chunked capture logic; it now uses 512-token chunks. The Gemma model lookup remains `models/clip/`.
- Windows/ComfyUI execution remains to be validated locally.

## Gemma resolver corrected to exact configured file (2026-12-16)

- The previous fix still used ComfyUI's `folder_paths` category mechanism for Gemma. That was not sufficient to guarantee `models/clip`.
- Gemma dropdown now exposes the configured `settings.GEMMA_GGUF` filename only; execution and `IS_CHANGED` resolve that exact configured path directly.
- Gemma no longer calls `folder_paths` for discovery or resolution. `GEMMA_N_BATCH` remains 512.
- Local Windows/ComfyUI validation is still required.


## Gemma conditioning worker validation passed (2026-12-16)
- User supplied a successful real run: status `ok`; conditioning shape `[1, 1024, 6144]`; dtype `torch.float32`; device `cpu`; finite `true`; Gemma worker exit code `0`; conditioning device `cpu`.
- This confirms the configured Gemma load, hidden-state capture, connector projection, and worker result transfer completed for this test. It supersedes earlier entries that described ComfyUI worker conditioning as still unvalidated.
- Scope: this result validates conditioning only; downstream Sulphur 2 sampling/rendering is not claimed as tested by this result.


### 2026-12-16 — ComfyUI paired-stream sampler adapter

- Added conditioning/sampler_node.py and registered Custom Sulphur 2 Sampler in nodes.py.
- The adapter extracts the existing conditioning tensor/mask, accepts the video and audio latent dictionaries from ComfyUI, calls the existing 48-block paired-stream sampler, and returns the two sampled latent dictionaries separately.
- Extended T2VPipeline with optional external conditioning, AV latent inputs, and video noise-mask support. Existing standalone calls continue through the original Gemma/latent initialization path when those optional inputs are absent.
- External-latent mode derives video geometry from the incoming latent shape, validates video/audio channel layouts, and avoids loading/decoding the VAEs.
- Mask handling follows ComfyUI's latent convention: mask 0 preserves the supplied image latent; mask 1 allows denoising. The input mask is retained in the returned video latent dictionary.
- Static review only. No Python/ComfyUI runtime is available in this remote editing session; local Windows import, T2V, and I2V runs remain required. Do not claim runtime acceptance before those tests.


### Sampler adapter follow-up fixes

- Removed the UI maximum from sampler steps; only non-positive step counts are rejected by the pipeline.
- Corrected soft-mask handling so the incoming video latent is blended with its preserved source once before sampling and again at each denoising boundary. Mask value 0 keeps the source latent; value 1 allows full denoising.
- Adjusted final CUDA cleanup validation to compare against the pre-existing allocation baseline, because ComfyUI may own CUDA allocations before this node starts.
- External conditioning correctly records that the upstream isolated Gemma worker has already exited.
- Latest code commit: `fc926b3f141108b75cea0d0edf125cf70622cc8a`.
- These are source-level corrections; local ComfyUI validation remains pending.


### ComfyUI registration import fix

- Fixed the actual startup blocker: the sampler imported the standalone pipeline at custom-node discovery time, while that pipeline and its runtime used top-level `management` / `pipelines` imports. Those names are not valid when ComfyUI loads this repository as a custom-node package.
- Converted pipeline/runtime imports to package-relative imports and made `pipelines` exports lazy so loading the sampler does not eagerly import the unrelated I2V pipeline.
- Verified by source scan that the T2V pipeline and its transitive runtime modules no longer contain top-level `management` or `pipelines` imports.
- Latest fix commits: `a21c7b5`, `e683f9d`, `d190d16`, `c308ee6`, `107379e`, `d050bde`, `d11bb5c`, `555f90c`, `c9ae6f4`, `25f4a0a`, `8e78505`, `e4dcf57`, `ab1914a`, `77e25c4`, `81ebed6`, `99840b7`.
- Restart ComfyUI after pulling this branch. Runtime registration still needs confirmation in the user's local log.


### Sampler live transformer-block progress

- Added ComfyUI's hidden `unique_id` to the sampler node and wired the pipeline's existing `block_progress` callback into `comfy.utils.ProgressBar(..., node_id=unique_id)`.
- The node's inline progress indicator advances after every completed transformer block. Its total is `steps × total_blocks` (the actual paired video/audio block executions), so it reports whole-run block progress rather than only denoising-step progress. The callback receives `completed_blocks`, `total_blocks`, step index, and total pairs from the sampler runtime.
- Added total block-step pairs to final diagnostics. No progress updates are emitted from inside an unfinished transformer block.
- Code commits: `dfade8d`, `d2fc7b9`, `59d406a`.
- Requires local ComfyUI confirmation that the inline node progress bar is visible during sampling.


### ComfyUI sampler cancellation

- Wired `comfy.model_management.throw_exception_if_processing_interrupted()` into the pipeline cancellation callback. The existing pipeline checks this callback after each completed transformer block, so ComfyUI's normal queue Cancel interrupts sampling at the next block boundary rather than waiting for all remaining blocks.
- The sampler translates the pipeline's internal cancellation signal back into ComfyUI's native `InterruptProcessingException`, preserving normal queue-cancel behavior and preventing cancelled latents from being returned as successful outputs.
- Code commits: `eeb9230`, `bac4695`.
- Local queue-cancel behavior still needs verification in ComfyUI.


## 2026-12-16 — Sampler seed range

The sampler seed input omitted `max`, leaving ComfyUI's integer widget without the intended full seed range. Updated it to `0..0xFFFFFFFFFFFFFFFF` and changed the default from `1234` to a representative 15-digit seed. This is a source-level correction; the user's local ComfyUI UI still needs to confirm randomized values are long.


## 2026-12-16 — Scalerack image preprocessing node

Added `Scalerack Image Resize & Crop` as an independent ComfyUI IMAGE node. It calls the public Scalerack `magic_kernel_sharp` API to resize each image to a cover-sized intermediate while preserving aspect ratio, then center-crops to the exact requested dimensions. It supports batched BHWC RGB/RGBA tensors, processes the resampling on CPU, and returns the result on the original tensor device/dtype. Scalerack is imported lazily so missing dependency does not prevent the other custom nodes from registering; runtime gives the install command. Added `scalerack>=0.3.1` to requirements. Local registration, output shape, and image-quality validation remain pending.


## 2026-12-16 — Sampler console progress and ETA

The ComfyUI sampler adapter now writes one compact JSON progress record to the original stdout after each completed transformer block-step pair. Records include completed/total pairs, percentage, current step, last completed block, elapsed seconds, and ETA seconds. ETA uses the measured average duration between completed pairs after the first pair, deliberately excluding pre-sampling model load/setup time; the first record uses a null ETA until a duration can be measured. This reuses the existing pipeline progress callback and adds no model execution. Source-level review only; local ComfyUI console behavior and ETA accuracy still require a user run. Code commits: `dd5b8e3`, `81c8383`.


### 2026-12-16 — Sampler progress uses ComfyUI logging

- Replaced the direct `sys.__stdout__` write with `logging.getLogger(__name__).info(...)` in `conditioning/sampler_node.py`.
- Progress JSON records now go through Python's configured logging handlers and propagate to ComfyUI's root logging configuration, instead of bypassing it to the launching terminal (such as PyCharm).
- This is a source-level change. Verify on the next local run that records appear in the ComfyUI console; no local runtime is available in this editing session.

### 2026-12-16 — Correct I2V sampler parity with official Sulphur 2 workflow

- Investigated the reported output: the source image appeared in the first frame, followed by orange/garbled frames and a different subject. Upstream `LTXVImgToVideoInplace` confirms the mask convention already implemented in the adapter: the encoded image region is mask `0`; generated regions are mask `1`. Inverting this mask would be incorrect.
- Compared the custom sampler with the published Sulphur 2 distilled I2V workflow. The official workflow uses `LTXVScheduler` with `max_shift=4`, `base_shift=1.5`, `stretch=true`, `terminal=0.1`, and `euler_ancestral_cfg_pp`. The custom masked I2V path instead used a fixed legacy sigma table and deterministic Euler integration. That is a sampler mismatch, not a mask-polarity issue.
- Added `make_ltx_sigma_schedule(steps, video_tokens, ...)`, matching the ComfyUI LTX scheduler's token-dependent shift and terminal stretch. A one-step guard avoids division by zero in the upstream stretch formula.
- Masked I2V now uses the native shifted LTX sigma schedule and retains deterministic Euler integration. The official CFG++ sampler requires a real unconditional model pass; this positive-only conditioning interface does not provide one, so CFG++ is not approximated with a different ancestral formula. After each step, masked reference regions are restored to `clean + sigma_next * fixed_noise`; at sigma zero they become the exact clean input latent.
- T2V's existing fixed schedule and deterministic Euler path are unchanged. The change is isolated to runs that carry a video `noise_mask`.
- Formula checks passed for 1/2/3/4/8-step schedules. This is not a local ComfyUI runtime test. User must run the next I2V generation to validate visual identity preservation.


## 2026-12-16 — ComfyUI I2V and T2V generation tests passed

- User confirmed the corrected ComfyUI I2V output is perfect.
- User also confirmed I2V works with reference audio.
- User then ran a T2V regression test and confirmed the output is perfect.
- Both ComfyUI generation modes are therefore accepted on the user's machine for these tests.
- Retain the current architecture: ComfyUI T2V and masked I2V both use `pipelines/t2v_pipeline.py`; the dedicated standalone `i2v_core.py` remains a reference and is not needed for the currently working ComfyUI path.
- The standalone reference branch was not modified.


## 2026-12-16 — One-time ComfyUI working-set trim before sampling

Implemented in `conditioning/sampler_node.py` on `comyfy-sulphur2-dev` (commits `8294b03` and `22280f5`). At the start of the sampler node, after upstream conditioning has completed, the adapter now runs `gc.collect()` and invokes Windows `psapi.EmptyWorkingSet` once. This occurs before pipeline construction and transformer block execution. Existing per-7-block trimming remains untouched. The trim is best-effort and is reported in `working_set_trim_before_sampling` diagnostics; failures do not stop generation. This is an OS working-set trim only: it does not unload ComfyUI's audio/video VAEs, clear CUDA cache, or alter sampling state. Windows runtime validation remains pending.


## 2026-12-16 — First standalone I2V input-parity test added

- Added `temp_tests/test_i2v_preprocess_parity.py` on branch `standalone_sulphur2-dev`.
- The test feeds the same local reference image through the standalone PIL/Scalerack preprocessing function and the ComfyUI `ScalerackImageResizeCrop` node implementation, then compares output shape, finite values, resized geometry, and pixel differences.
- Default target is 544×256, matching the current ComfyUI workflow. Acceptance threshold is one 8-bit pixel level (1/255 maximum absolute difference).
- CPU-only; does not import ComfyUI, load model weights, use CUDA, or write files. Output is one compact JSON object.
- Not yet run: the local reference image and Windows Python environment are available only on the user's machine.
- Next: user runs the script locally. If it passes, add the next isolated tests for `LTXVImgToVideoInplace` and `LTXVEmptyLatentAudio`. Reference WAV/mask work remains deferred until the no-reference path is validated.


### 2026-12-16 — Standalone preprocessing test import correction

- The first test script incorrectly imported `image_nodes.scalerack_resize`. That module is part of the ComfyUI custom-node package and is not available in the standalone test environment; the user's `ModuleNotFoundError` exposed the mistake.
- Removed the custom-node import. The test now contains a small self-contained reference implementation of the node's Scalerack ndarray resize/center-crop operations and compares it with the standalone PIL/Scalerack preprocessing function.
- The standalone test has no ComfyUI imports, node package dependency, or ComfyUI runtime requirement.
- Corrected script commit: `ac9e5f593175ae715377575a6ae62d3d2e15153d`.
- Not yet run locally; preprocessing parity remains unverified.


### 2026-12-16 — Standalone test project-root import fix

- User's run exposed `ModuleNotFoundError: pipelines`: Python starts with `temp_tests/` on `sys.path` when the script is invoked by file path.
- Test now derives the repository root from `Path(__file__).resolve().parents[1]` and adds it to `sys.path` before importing the standalone `pipelines` package. No ComfyUI path or import is added.
- Code commit: `1aba054938d55b49fac8144124225328b116bcc6`. Test remains pending.


## Standalone Sulphur 2 I2V parity — 2026-12-16

User-run results:
- `i2v_preprocess_parity`: PASS. 1344×768 source to 544×256; both paths resized to 544×311; output `[1,256,544,3]`; max absolute difference 0.0019608736, tolerance 0.0039225686.
- `i2v_video_latent_parity`: PASS. Samples and noise mask exactly equal; samples `[1,128,13,8,17]`, mask `[1,1,13,1,1]`; mask values `[0.0,1.0]`; strength 1.0.
- Both CPU-only, no ComfyUI imports, model loads, CUDA, or file writes. Video test uses synthetic encoded latent and validates insertion/mask semantics only, not VAE encoding or generation.
- Next: empty audio latent parity, then combined no-reference I2V input preparation. Reference audio remains Phase 2.

- Empty-audio parity test first run failed before assertions: `inspect_t2v_latent_geometry.py` used `from ...management.settings` despite being imported as top-level `pipelines.runtime...`. Replaced with `from management.settings`; repo root is added to `sys.path` by the test. Fix commit `0cc07f3b03d628b1c78ffa7871bec17c8fd4edb6`. Awaiting user rerun.


### 2026-12-16 — Standalone empty-audio latent parity passed
- User's CPU-only test confirms the empty audio latent shape equals geometry: `[1,8,101,16]` for 97 frames at 24 FPS; values are finite and zero-filled, dtype `torch.float32`, device CPU.
- No ComfyUI imports, CUDA, VAE weight loading, or file writes.
- This closes the third isolated no-reference I2V input check; next combine preprocessing, video latent insertion/mask, and empty audio latent construction into one input-contract test, without running the sampler.
- Audited `management/settings.py`: `LTX_GGUF` already targets the required Sulphur 2 GGUF filename. No settings edit needed.


### 2026-12-16 — Combined no-reference I2V input-contract test added
- Added `temp_tests/test_i2v_no_ref_input_contract.py` (commit `f1e563d7996844fa5a910154ae72447408529f0f`).
- Combines the passing image preprocessing, video latent/mask, and empty audio latent checks into one run. Uses the same reference image and configured VAE metadata; no VAE weights, CUDA, sampler, ComfyUI imports, or file writes.
- Awaiting user result. This remains input preparation only, not a generation test.


### 2026-12-16 — Corrected current test scope to no start frame
- User clarified that current work must be without a start image; start-frame preprocessing and `LTXVImgToVideoInplace` latent insertion are later work.
- Replaced `temp_tests/test_i2v_no_ref_input_contract.py` in commit `7fe7e6233e3288d8430191c0fedb5734ebd854e3`. It no longer accepts/loads an image or imports the image-preprocess/video-latent parity tests. It checks only empty video/audio latent geometry and zero initialization from VAE metadata.
- The earlier image preprocessing and video latent parity tests passed their isolated checks but are explicitly deferred; they do not validate the no-start-frame path.
- Run: `python temp_tests\\test_i2v_no_ref_input_contract.py`.


### 2026-12-16 — User ran previous combined image-conditioned test
- Result PASS for image preprocessing parity, synthetic start-frame video latent/mask parity, and zero-filled empty audio latent shape. Image [1,256,544,3], max diff 0.00196087; video [1,128,13,8,17], mask [1,1,13,1,1], both equal; audio [1,8,101,16] zero-filled. No Comfy imports, CUDA, VAE weights, sampler, or writes.
- The supplied command included an image path and output contained image_* fields, proving the local checkout executed the old combined version. Do not count this as the corrected no-start-frame test.
- After pulling commit 7fe7e6233e3288d8430191c0fedb5734ebd854e3, run python temp_tests\test_i2v_no_ref_input_contract.py with no image argument. Expected test label: no_start_frame_empty_av_latent_contract.


### 2026-12-16 — Corrected no-start-frame contract test PASS
- User ran the corrected test with no image argument. Output: `no_start_frame_empty_av_latent_contract`, status `ok`; start_image_used=false; reference_audio_used=false; sampler_invoked=false.
- Video latent `[1,128,13,8,17]`, audio latent `[1,8,101,16]`; both float32 and zero-filled; 97 frames at 24 FPS.
- No ComfyUI imports, CUDA, VAE weights, or file writes.
- Scope is geometry and empty-input construction only. Next investigate the real standalone T2V runtime's latent construction and sampler handoff; do not mistake this for sampler or full-generation validation.


### 2026-12-16 — T2V runtime trace after no-start-frame contract pass
- Inspected `pipelines/t2v_pipeline.py` latent initialization. When no external video/audio latents are provided, it derives shapes from VAE metadata, seeds with `args.seed`, creates random video and audio noise, and uses an all-ones video mask.
- Therefore the successful contract test's zero-filled tensors are shape/geometry fixtures, not the actual no-start sampler inputs. Actual runtime noise initialization and sampler handoff remain untested.


### 2026-12-16 — Actual no-start T2V initializer test added
- Extracted the exact runtime branch into `pipelines/runtime/t2v_latent_init.py`; `t2v_pipeline.py` now calls this helper when no external AV latents are supplied.
- Preserved operation order and semantics: manual seed, random video tensor, random audio tensor, all-ones video mask with full spatial/temporal shape.
- Added `temp_tests/test_no_start_t2v_noise_init.py` to test shapes, finite/nonzero noise, mask, deterministic seed repeatability, CPU-only operation, and absence of ComfyUI imports or file writes.
- Awaiting user run. This validates initialization, not transformer projection or sampler execution.


### 2026-12-16 — Actual no-start T2V seeded noise initialization PASS
- User result: `no_start_t2v_seeded_noise_init` status `ok`; video `[1,128,13,8,17]`, audio `[1,8,101,16]`, mask `[1,1,13,8,17]` all ones; deterministic seed repeatability; finite and nonzero noise; CPU float32.
- No CUDA, ComfyUI imports, model loading, or file writes.
- Exact extracted runtime initializer is validated. Next isolate and test the real latent-to-token reshape and patchify projection boundary before any transformer block execution.


### 2026-12-16 — No-start T2V real projection test added
- Added `temp_tests/test_no_start_t2v_real_projection.py`.
- Test uses VAE metadata for 97 frames at 24 FPS and 544×256, the exact shared seeded-noise initializer, real GGUF patchify weights, production `project()` function, and runtime reshape ordering.
- Checks token counts, video/audio projected widths 4096/2048, finite outputs, and all-ones mask. CUDA FP16; no transformer blocks or sampler; no ComfyUI imports or file writes.
- Awaiting local result.


### 2026-12-16 — Projection test import error fixed
- User hit `ImportError: attempted relative import beyond top-level package` importing `pipelines.runtime.transformer_input_projection`.
- Changed its imports to absolute repo-root paths (`management.settings`, `pipelines.runtime.inspect_t2v_latent_geometry`). No algorithm changes.
- Awaiting rerun of `temp_tests/test_no_start_t2v_real_projection.py`.


### 2026-12-16 — No-start T2V real GGUF patchify projection PASS
- User ran `temp_tests/test_no_start_t2v_real_projection.py`: status `ok`.
- At 97 frames, 24 FPS, 544×256, video latent [1,128,13,8,17] reshaped to [1,1768,128] and projected to [1,1768,4096]; audio latent [1,8,101,16] reshaped to [1,101,128] and projected to [1,101,2048].
- Real Sulphur GGUF patchify weights, FP16 CUDA, finite outputs, all-ones video mask. Peak CUDA allocation 61,575,680 bytes (~58.7 MiB).
- No transformer blocks loaded, sampler invoked, ComfyUI imported, or files written.
- This closes the actual latent initialization + tokenization + input projection checks. It does not establish block input preparation or transformer execution.
- Next isolate the exact first transformer-block input boundary with real projected AV states and conditioning/AdaLN inputs. Keep it to the first block boundary; do not run all 48 blocks or full generation yet.


### 2026-12-16 — First transformer-block input boundary test added
- Added `temp_tests/test_no_start_t2v_first_block_input_boundary.py`.
- Uses actual no-start seeded noise, real GGUF patchify projections, all eight real AdaLN modules, block-0 learned modulation tables, and production video/audio/cross-stream RoPE.
- Checks first-block AV/context/AdaLN tensor shapes and finite values without loading transformer block projection weights or executing a block.
- Conditioning contexts are deterministic synthetic shape-valid tensors; this test does not claim Gemma conditioning parity.
- No ComfyUI imports, VAE weights, sampler, or file writes. Awaiting GTX 1650 result.


### 2026-12-16 — Repeated relative-import failure corrected
- Fixed `pipelines/runtime/adaln_timestep.py`: `...management.settings` → `management.settings`.
- Fixed `pipelines/t2v_pipeline.py`: `..management.settings` → `management.settings`, because the first-block test imports production helpers from this module.
- Audited the imported runtime/test modules for other root-level `management` / `pipelines` relative imports; remaining relative imports are within their owning package.
- Import-only correction; no sampling/model behavior changed.


### 2026-12-16 — No-start first transformer-block input boundary PASS
- User result: `no_start_t2v_first_block_input_boundary` status `ok`, 97 frames @24 FPS, 544×256, video tokens 1,768, audio tokens 101.
- Real GGUF patchify and AdaLN paths, six real block-0 modulation tables, production RoPE; all first-block inputs finite and shapes matched.
- AV contexts [1,1024,4096] and [1,1024,2048] were synthetic shape-valid tensors; not Gemma conditioning.
- Peak CUDA allocation 589,608,448 bytes (~562.3 MiB). No transformer blocks loaded/forwarded, no sampler, ComfyUI import, or file writes.
- Next bounded step: load/execute only paired block 0 using real GGUF weights and synthetic contexts; no full sampler/48-block stack.


### 2026-12-16 — Single real paired block test prepared
- Extended `temp_tests/test_no_start_t2v_first_block_input_boundary.py` beyond the input-only boundary to call production `sequential_paired_stream.execute_block` for block 0 only.
- Uses real GGUF block-0 attention, FFN, and modulation weights; real patchify/AdaLN inputs and production RoPE. Context tensors remain synthetic shape-valid fixtures, not Gemma conditioning.
- Adds a 1 GB free-VRAM safety reserve; checks video/audio output shapes and finite values. No sampler and no other transformer blocks. Awaiting user run.


### 2026-12-16 — No-start T2V single real paired transformer block PASS
- User ran the upgraded first-block test successfully on GTX 1650.
- Exactly block 0 executed through production `execute_block` with real GGUF weights; output video [1,1768,4096], audio [1,101,2048], both finite.
- Real patchify/AdaLN inputs, block tables, and production RoPE. Context tensors remain synthetic shape-valid fixtures, not Gemma output.
- Peak CUDA allocation: 543,213,056 bytes (~518 MiB); largest staged matrix: 134,217,728 bytes (128 MiB).
- No sampler, no second block, no ComfyUI imports, and no file writes.
- Next: bounded two-block sequential test, passing block-0 outputs to block 1; still no sampler/full stack.


### 2026-12-16 — Two-block sequential T2V test prepared
- Added `temp_tests/test_no_start_t2v_two_real_paired_blocks.py`.
- Reuses real no-start latent initialization, patchify projection, AdaLN and production RoPE setup; executes real paired blocks 0 then 1, feeding the first block's AV outputs into the second.
- Checks both block outputs for expected video/audio shapes and finite values; reports staged matrix bytes by block and peak CUDA memory.
- Retains a 1 GiB free-VRAM safety reserve per block. Contexts are synthetic shape-valid fixtures, not Gemma conditioning.
- No sampler, full 48-block stack, ComfyUI imports, or file writes. Awaiting GTX 1650 result.


### 2026-12-16 — No-start T2V two sequential real paired blocks PASS
- User result: `no_start_t2v_two_sequential_real_paired_blocks`, status `ok`, on GTX 1650.
- Real paired blocks 0 and 1 executed sequentially; block-0 video/audio outputs fed directly into block 1.
- Final video [1,1768,4096] and audio [1,101,2048] outputs finite.
- Per-block maximum staged matrix: 134,217,728 bytes (128 MiB); peak CUDA allocation: 558,110,208 bytes (~532 MiB).
- Conditioning contexts remain synthetic shape-valid fixtures, not Gemma output. No sampler, ComfyUI imports, or file writes.
- Next bounded test: four sequential real paired blocks (0–3), checking finiteness after every block; no sampler/full stack.


### 2026-12-16 — Four-block sequential T2V test prepared
- Added `temp_tests/test_no_start_t2v_four_real_paired_blocks.py`, executing paired blocks 0–3 sequentially and feeding each AV output forward.
- Checks shapes and finite values after every block; 1 GiB free-VRAM reserve per block.
- Real GGUF weights; contexts remain synthetic shape-valid fixtures. No sampler, full stack, ComfyUI, or file writes. Awaiting GTX 1650 result.


### 2026-12-16 — Four-block T2V result and working-set trim invariant

User confirmed `no_start_t2v_four_sequential_real_paired_blocks` PASS: blocks 0–3, video [1,1768,4096], audio [1,101,2048], finite outputs; synthetic shape-valid contexts; 128 MiB maximum staged matrix per block; peak CUDA 558,110,208 bytes. No sampler, ComfyUI imports, or file writes.

Do not lose the memory-management invariant: invoke Windows process working-set trim (`trim_working_set`) every 7 transformer blocks. It is not CUDA cache cleanup. Keep the cadence and verify the call in the next 8-block sequential test, immediately after block 7; check that execution continues and outputs remain finite.


### 2026-12-16 — Next test: eight sequential paired blocks with working-set trim

Added `temp_tests/test_no_start_t2v_eight_real_paired_blocks.py` (commit `2c80610b719db0c86cb409da72e445d469d43a03`). It executes blocks 0–7 sequentially and calls production `trim_working_set()` after block 7, with an explicit Windows failure if trimming is not invoked. GC and CUDA cache cleanup occur at each block boundary. Real GGUF weights; synthetic shape-valid conditioning contexts; no sampler, ComfyUI imports, or file writes. Awaiting local result.


### 2026-12-16 — Eight-block T2V PASS; visible console progress invariant

User confirmed `no_start_t2v_eight_sequential_real_paired_blocks` PASS: blocks 0–7, finite video [1,1768,4096] and audio [1,101,2048], working-set trim after block 7 true, max staged matrix 134,217,728 bytes per block, peak CUDA allocation 558,110,208 bytes. Context remains synthetic shape-valid, not Gemma. No sampler, ComfyUI imports, or file writes.

Important workflow rule: all long-running tests must emit compact, flushed console progress while executing—stage labels, block X/N, block completion, and working-set trim events. Never rely on a final JSON-only result. Updated eight-block test to print progress (commit `7d93d44caa3706411ad5b05cdc8655c5f4f3c1c4`).

Next test is 16 sequential blocks (0–15), with progress and mandatory Windows `trim_working_set()` after block 7 and block 14; script `temp_tests/test_no_start_t2v_sixteen_real_paired_blocks.py`, commit `371007e0b303491a243b5a30207b6b2e67a9abd6`.


### 2026-12-16 — Sixteen-block sequential real paired T2V PASS

User result: `no_start_t2v_sixteen_sequential_real_paired_blocks`, status `ok`, GTX 1650.

- Blocks 0–15 executed sequentially with real GGUF weights; AV outputs were passed from each block into the next.
- All outputs finite; video `[1,1768,4096]`, audio `[1,101,2048]`.
- Real patchify/AdaLN/block weights and production RoPE; contexts synthetic shape-valid, not Gemma output.
- Maximum staged matrix per block 134,217,728 bytes; peak CUDA 558,110,208 bytes.
- Working-set trim events after zero-based blocks 6 and 13 (human blocks 7 and 14), both invoked successfully. No sampler, ComfyUI imports, or file writes.

Reusable API design decision: make working-set trimming a first-class pipeline setting rather than a test-only behavior. Add `working_set_trim_interval` to `T2VPipelineConfig` (default 7), allow a per-call override, validate positive integer values, and centralize boundary counting in the production paired-block execution loop. Emit progress/telemetry when each trim is invoked. The production Windows `trim_working_set()` remains separate from CUDA cache cleanup. Do not silently disable the trim in the low-VRAM default configuration.

Added `temp_tests/test_no_start_t2v_forty_eight_real_paired_blocks.py` (commit `4e8775e4415e4dedef5cb76e589e389f41ea6401`): full 48-block sequential execution, real GGUF block weights, synthetic contexts, flushed per-block progress, and working-set trim every 7 completed blocks. Awaiting user run.


### 2026-12-16 — Full 48-block sequential paired T2V PASS and trim API implementation

User result: `no_start_t2v_48_sequential_real_paired_blocks`, status `ok`, GTX 1650.

- Blocks 0–47 executed sequentially with real GGUF block weights; AV outputs passed forward; all video/audio outputs finite.
- Output shapes: video `[1,1768,4096]`, audio `[1,101,2048]`. Maximum staged matrix 134,217,728 bytes/block. Peak CUDA allocation 558,110,208 bytes.
- Working-set trim events after zero-based blocks 6, 13, 20, 27, 34, and 41 (human blocks 7, 14, 21, 28, 35, 42), all invoked successfully. No sampler, ComfyUI imports, or file writes; contexts remain synthetic, not Gemma output.

Reusable API implemented in `pipelines/t2v_pipeline.py`: `T2VPipelineConfig.working_set_trim_interval` defaults to 7; constructor/config and per-call override supported. Only positive integers accepted. Trim cadence counts completed transformer block executions across sampler steps. Every trim produces a flushed `working_set_trim` progress event and is included in result metadata. Keep OS working-set trim separate from CUDA cache cleanup. Implementation commits: `273e6a986db45cc4969ecba1e93222bfc3261691`, `5f07b1ca7fffb094db7b5c12afc26fe38aa7065c`, `7f9b2d9230ef92c6bf5fc72ea812d7cfe3289e59`.

Added CPU-only API contract test `temp_tests/test_t2v_working_set_trim_api.py` (commit `e3e5ecb934e860bc9e71921d7f36366834cd1cd6`), awaiting user result. Test command: `python temp_tests/test_t2v_working_set_trim_api.py`.


### 2026-12-16 — Reusable working-set trim API test PASS

User result: `t2v_working_set_trim_api`, status `ok`.

- Default interval 7; config override 3; constructor override 5.
- Ten invalid interval values rejected across constructor and per-call override validation; CUDA not required.
- This verifies the public API contract. The full-stack 48-block test separately verifies production trim events at the configured cadence.
- Next engineering target: use actual Gemma conditioning instead of synthetic shape-valid contexts, then validate the 48-block paired transformer plus sampler. Continue no-start/no-reference-audio T2V only.


### 2026-12-16 — Real Gemma conditioning test prepared

- User confirmed `t2v_working_set_trim_api` PASS: default interval 7, config 3, constructor override 5, ten invalid values rejected.
- `run_conditioning_isolated(..., use_cache=False)` now bypasses both prompt-cache read and write, allowing a test to demonstrate actual Gemma GGUF + connector execution.
- Added `temp_tests/test_no_start_t2v_real_gemma_conditioning.py`: isolated worker; expects CPU float32 combined context `[1,1024,6144]`, boolean mask `[1,1024]`, video/audio splits `[1,1024,4096]` and `[1,1024,2048]`; checks finite values, worker exit, and absence of llama_cpp imports in parent. No transformer/sampler. Awaiting user run.


### 2026-12-16 — Real Gemma conditioning PASS
`no_start_t2v_real_gemma_conditioning`: real Gemma GGUF + connector, cache disabled. Output context `[1,1024,6144]` float32; video `[1,1024,4096]`; audio `[1,1024,2048]`; mask `[1,1024]` all valid; finite. CUDA conditioning worker exited cleanly; parent had no `llama_cpp`. No transformer blocks, sampler, or file writes. Proceed to real-conditioning + production 48-block integration.


### 2026-12-16 — Real Gemma full sampler integration test prepared
Added `temp_tests/test_no_start_t2v_real_gemma_full_sampler.py`. It invokes the public `T2VPipeline` with pipeline-owned isolated Gemma GGUF + connector conditioning, then all 48 paired GGUF transformer blocks and one sampler step. It validates finite updated video/audio latents, worker lifecycle and llama_cpp isolation, geometry, and trim events at the default 7-block cadence. Uses no-start/no-reference-audio T2V only. VAE decode is disabled; no files are written. Awaiting GTX 1650 result.


### 2026-12-16 — Real Gemma + complete 48-block sampler PASS
User result `no_start_t2v_real_gemma_full_sampler`: status `ok`. Pipeline-owned real Gemma GGUF + connector produced `[1,1024,6144]`; isolated conditioning child exited before transformer reader opened; `llama_cpp` absent from transformer process. All 48 paired real GGUF transformer blocks executed for one sampler step (48 block-step pairs). Sampler finite; both modalities updated. Final finite latents: video `[1,128,13,8,17]`, audio `[1,8,101,16]`. Working-set trim interval 7, successful events after blocks 7,14,21,28,35,42. Peak CUDA allocation 542,465,536 bytes; elapsed 317.245 s. VAE decode disabled and no files written. Next stage: validate VAE decode/output separately using sampled latents, still no-start/no-reference-audio T2V.


### 2026-12-16 — Real Gemma T2V VAE decode integration test prepared
Added `temp_tests/test_no_start_t2v_real_gemma_vae_decode.py`. It runs the complete no-start T2V pipeline with real Gemma GGUF + connector conditioning, 48 paired transformer blocks, one sampler step, and both standalone VAEs. Checks decoded video `[1,97,256,544,3]`, stereo audio shape/sample rate, finite tensors, and no media/latent file output. Includes preflight for all model assets and flushed stage/block/trim progress. Awaiting GTX 1650 result; no start image/reference audio.


## 2026-12-16 — Full no-start T2V VAE decode PASS

Test `temp_tests/test_no_start_t2v_real_gemma_vae_decode.py`: real pipeline-owned Gemma GGUF + connector; 48 transformer blocks; 1 sampler step; standalone video and audio VAE decode. Video `[1,97,256,544,3]`, audio `[1,2,192480]`, sample rate 48,000 Hz; both outputs finite. Peak CUDA 542,465,536 bytes; elapsed 291.051 s. No media or latent file written. Confirms full in-memory generation/decode path, not media encoding/muxing.


### 2026-12-16 — Real Gemma T2V MP4 mux integration test prepared

Added `temp_tests/test_no_start_t2v_real_gemma_mux.py` (commit `31541a7acd664c702f60fa03530c991212777599`). It runs pipeline-owned Gemma GGUF + connector conditioning, all 48 paired transformer blocks, one sampler step, both standalone VAEs, then the production `_write_joined_media` H.264/AAC MP4 path. Output is `outputs/no_start_t2v_mux_test.mp4`. The test verifies the media metadata (97 frames, 544×256, 24 FPS; stereo 48 kHz audio, 192,480 samples), confirms both streams are present, and asks FFmpeg to decode both streams from the resulting MP4. It does not write latent/intermediate files. Awaiting user execution result.


### 2026-12-16 — Real Gemma no-start T2V MP4 mux PASS

User result for `temp_tests/test_no_start_t2v_real_gemma_mux.py`: `status=ok`. Real pipeline-owned Gemma GGUF + connector conditioning, all 48 paired transformer blocks, one sampler step, standalone video/audio VAEs. MP4 written to `C:\\Users\\User\\Desktop\\tests\\lite_video\\outputs\\no_start_t2v_mux_test.mp4`, 2,580,835 bytes. Video stream: 97 frames, 544×256, 24 FPS. Audio stream: stereo, 48,000 Hz, 192,480 samples. FFmpeg successfully decoded both streams from the final MP4. Peak CUDA 542,465,536 bytes; elapsed 285.69 s; no latent file written. Complete no-start T2V generation/decode/encode/mux path validated. Next test scope is separate I2V, pending user-supplied image path and prompt.


### 2026-12-16 — Real-image I2V integration test prepared

Added `temp_tests/test_i2v_real_gemma_mux.py` (commit `e3988bda50304b49ebe37be5c476c3be1cac7f5e`). User-supplied image: `C:\\Users\\User\\PycharmProjects\\WAN_VIDEO\\frames\\Testing\\start_frame.png`. Prompt: `the woman looks at the camera and says 'Well, sure looks like it works' and she giggles.` No reference audio. Test runs 544×256, 97 frames / 24 FPS, 4 sampler steps, real Gemma GGUF + connector, all 48 paired AV transformer blocks, standalone video/audio VAE decode, and production MP4 mux to `outputs/i2v_start_frame_test.mp4`. Checks exact first-latent preservation after every sampler step, both MP4 streams and FFmpeg decode, image encode metadata, and no latent-file writes. Progress is flushed during stages and blocks, including working-set trim checkpoints. Awaiting user run.


### 2026-12-16 — I2V standalone import correction

The initial I2V test run failed before execution because `pipelines/i2v_pipeline.py` imported settings with `..management.settings`. Root-launched tests require `management.settings`, as used by T2V. Corrected and committed as `d575ed71316c79e4e07201d455c5f37025291d9e`. Awaiting rerun; no I2V generation result yet.


### 2026-12-16 — I2V configurable working-set trim implementation

Added the T2V-equivalent reusable trim setting to I2V. I2VPipelineConfig.working_set_trim_interval defaults to 7; config/constructor and per-call overrides are supported and strictly validated as positive integers. The I2V runtime now counts completed transformer block executions across all sampler steps, calls trim_working_set() at the configured cadence, raises on Windows trim failure, emits flushed working_set_trim progress events, and returns interval/event/support metadata. This is process working-set trimming, not a replacement for CUDA cache cleanup. Added CPU-only API contract test temp_tests/test_i2v_working_set_trim_api.py. Awaiting user test and full I2V rerun.


### 2026-12-16 — TIA2V reference-audio implementation

Created a separate callable API in `pipelines/tia2v_pipeline.py` and its runtime in `pipelines/runtime/tia2v_core.py`. No edits were made to `pipelines/t2v_pipeline.py` or `pipelines/i2v_pipeline.py`.

The TIA2V contract is intentionally different from T2V/I2V: the source WAV is the duration authority and the final output audio. The Audio VAE encodes the WAV for transformer conditioning. The reference latent is paired with one fixed noise tensor; every sampler step restores `reference_latent + sigma_next * fixed_noise`, with zero audio denoise-mask timestep/AdaLN. The final sigma is zero, so the final reference latent must equal the encoded latent exactly. The model's audio velocity remains diagnostic and is not substituted for the source audio. Final MP4 mux uses the original WAV directly.

The image argument is optional. If supplied, the first video latent is pinned using the existing standalone I2V semantics. If omitted, the full video latent is denoised with no image-conditioned token prefix. Default frame count is selected from audio duration and FPS using the nearest valid causal frame count `9 + 8k`; the WAV itself is not truncated to that video frame count during mux.

The new API exposes `working_set_trim_interval=7`, positive-integer validation, optional per-call override, cancellation/progress callbacks, LoRA options, and optional configured maximum audio duration. The core emits flushed stage/block/trim progress and does not import ComfyUI or write intermediate latents.

Added `temp_tests/test_tia2v_pipeline_contract.py` for CPU-only public API checks. It is pending execution. Full runtime remains unvalidated until the real audio-reference end-to-end test passes. First regression should reproduce the previously passed 3.12-second `output.wav` case at 2 sampler steps; no step count is hard-coded into the pipeline.


Added the full TIA2V regression harness `temp_tests/test_tia2v_real_gemma_mux.py`. It uses the established 3.12-second reference WAV, optional start image, prompt “The woman speaks with basic hand gestures.”, 544×256, 24 FPS, and 2 sampler steps. It verifies 48 paired blocks per step, configured trim events, exact reference-latent restoration, source-WAV mux, and FFmpeg decoding of both streams. First run the CPU-only API contract test, then the full integration harness.


### TIA2V import-time indentation failure

User's first contract-test run exposed an `IndentationError` in the sampler around the optional image first-latent pin check. The check was indented under the non-finite guard after its unconditional raise. Fixed the block: finite validation now completes first, then the image-present path verifies the pinned latent, while the image-absent path checks the whole video latent changed. Commit `53187127fd6de73608783352e2a1e5fa8bd8e366`. Awaiting rerun of the CPU contract test; no full-generation validation yet.


### TIA2V CPU API contract — PASS

User-reported result: `{"status":"ok","test":"tia2v_pipeline_contract","default_trim_interval":7,"config_trim_override":3,"constructor_trim_override":5,"invalid_trim_values_rejected":12,"audio_3_12s_at_24fps_frames":73,"optional_image":true,"cuda_required":false}`. The public pipeline exports and optional image parameter import correctly; duration geometry maps 3.12s at 24fps to 73 causal frames; trim interval default and overrides are correct; invalid trim values and zero/negative steps are rejected. No CUDA was needed. Proceed to the full real-Gemma reference-audio test; runtime correctness is not yet established by this contract test.


### 2026-12-16 — Full real-Gemma TIA2V reference-audio + image MP4 integration — PASS

User-reported result: `tia2v_real_gemma_reference_audio_mux`, status `ok`.

- Image-conditioned TIA2V completed with the 3.12-second reference WAV; duration-derived video output: 73 frames, 544×256 at 24 FPS (3.0417 s), 2 sampler steps.
- All 48 transformer blocks executed for each step: 96 block-step pairs. Working-set trim events: 13, matching the configured 7-block cadence across the complete run.
- Reference audio latent remained bit-exact; final mux used the original WAV; FFmpeg decoded both MP4 streams.
- Output: `C:\\Users\\User\\Desktop\\tests\\lite_video\\temp_tests\\outputs\\tia2v_reference_audio_test.mp4` (286,120 bytes).
- No latent file written. Elapsed: 582.73 s.

This validates the full image-conditioned TIA2V path: real Gemma conditioning, 48-block AV sampling, fixed reference-audio preservation, standalone VAE/media output, original-WAV mux, and successful decode. The earlier CPU API contract test also passed. TIA2V is now end-to-end validated for this reference-audio case.
\n\n### Experimental T2V early-step block skipping — harness added, run pending\n\nAdded `temp_tests/test_t2v_early_step_block_skip.py` on `standalone_sulphur2-dev` (commit includes the isolated test harness). Experiment B runs the production T2VPipeline for 3 steps: 40 actual `execute_block` calls in steps 1 and 2, followed by all 48 in step 3. The bypass set is the evenly spaced zero-based indices `[5, 11, 17, 23, 29, 35, 41, 47]`; a bypass returns the incoming video/audio hidden states unchanged. This is intentionally a test-local monkeypatch restored in `finally`; `pipelines/t2v_pipeline.py` is unchanged. The harness uses real Gemma conditioning, the production VAEs and MP4 mux, emits console progress and per-step timings, and validates the final MP4 streams. **Not yet run locally; no quality or speed result is claimed.**\n