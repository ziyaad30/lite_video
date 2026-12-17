# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.

# TODO — Lite Video


## 0. Hard requirement: strictly sequential component residency

- [x] Enforce the exact stage order: (1) load Video + Audio VAE for encoding, encode, unload both; (2) load Gemma through `llama_cpp_python`, condition, unload Gemma and llama.cpp; (3) load transformer/sampling dependencies, sample, unload transformer and dependencies; (4) load Video VAE alone, decode video, unload it; (5) load Audio VAE alone, decode audio, unload it.
- [x] Never overlap heavyweight model weights or runtimes across stages. CPU-resident model weights still count as resident; moving a model to CPU is not unloading it.
- [x] Permit only the required data products (latents, conditioning tensors, masks and compact state) to survive between stages. Do not retain model objects, checkpoint state dictionaries, GGUF readers/mappings, or runtime handles.
- [x] Add explicit stage-boundary assertions and compact residency/RAM/VRAM reports. A stage must refuse to load if the prior stage has not fully closed.
- [x] Keep `llama_cpp_python` isolated to Gemma conditioning; do not import/initialize it during transformer or VAE stages.
- [x] Validate full-pipeline non-overlap independently; component-level decode tests do not prove orchestration-level isolation.


## 1. Foundation: Sequential Block Streaming

**This is the foundation of the entire project.** Establish and validate sequential block streaming before building the sampler, generation pipeline, or UI around it.

### Required behavior
- [x] Keep the GGUF model weights resident in CPU RAM.
- [x] Load and dequantize only the currently active transformer block onto the GPU.
- [x] Execute that block, then release its GPU weight allocations before loading the next block.
- [x] Preserve the required activations, residual state, and conditioning data across block transitions; do not discard state needed by later blocks.
- [x] Never load the full transformer onto the GPU as a fallback.
- [x] Keep peak GPU memory bounded by the active block, required working activations, and explicitly identified shared components.
- [x] Handle the actual checkpoint's tensor names, shapes, quantization types, and endpoint-block differences; do not assume every block has an identical layout.
- [x] Measure CPU RAM, VRAM, load/dequantization time, execution time, and release behavior during focused tests.

### Work required before implementation
- [x] Inventory the 48 main transformer blocks, including the distinct quantization layouts of blocks 0 and 47.
- [x] Map the outside-stack tensor groups to their owning modules, source call sites, invocation frequency, and stage lifetime; identify which output activations/conditioning must persist across stages.
- [x] Inventory the audio and video embedding connectors and their eight inner blocks each, including exact representative tensor names, shapes, and types.
- [x] Map connector tensor names to their operations and determine the execution order of their inner blocks from the official connector implementation.
- [x] Classify the remaining timestep/adaptive-normalization, patchify, output-projection, scale/shift, and audio/video conditioning tensors by execution role.
- [x] Map stage-based candidate residency policy for non-main-block components from official call sites: CPU source weights, temporary device staging for preparation/output, and sequential connector-block execution. Actual transfer/release measurements remain validation work.

### Validation gates
- [x] Prove GGUFReader exposes one selected block as mmap-backed payload views without copying other transformer blocks (new test: `debugging/test_gguf_block_mmap.py`).
- [x] Prove one selected quantized matrix can be dequantized on CPU without dequantizing the rest of its block (`debugging/test_gguf_single_tensor_dequant.py`; user test passed).
- [x] Prove one representative block can be materialized on GPU without loading other transformer blocks.
- [x] Prove that the block executes correctly with required activations/residual state preserved.
- [x] Prove that its GPU weights are released before the next block is loaded.
- [x] Prove sequential traversal works across the real checkpoint, including blocks 0 and 47.
- [x] Confirm measured peak VRAM stays within the intended low-VRAM budget on the GTX 1650 4GB.
- [x] Record concise JSON-only test results and findings in `dev_notes.md`.

**Do not move on to sampler or end-to-end generation work until this foundation is understood and validated.**


### Next focused test
- [x] Run the single-block mmap payload probe locally: `python debugging\\test_gguf_block_mmap.py`.
- Expected block-1 structure: 86 tensors / 249,664,256 stored bytes; all 86 payload arrays should be mmap-backed, with zero payload-copy bytes. This test intentionally performs no dequantization or CUDA work.


### Latest test result — 2026-12-13
- [x] Single-block mmap payload probe passed on block 1: 86/86 tensors mmap-backed; 249,664,256/249,664,256 bytes touched; zero payload-copy bytes; no dequantization or GPU use; 0.566 seconds.
- [x] Run the isolated single-tensor CPU dequantization probe: `python debugging\\test_gguf_single_tensor_dequant.py`.


### Reference and latest test result — 2026-12-13
- **IMPORTANT primary memory-optimization reference:** https://github.com/ziyaad30/Krea-2-LowVRAM. Use it for engineering/design lessons only; the absolute no-old-repository-code rule remains in force. Review its memory strategy in detail before finalizing LTX residency decisions.
- [x] Single-tensor CPU dequantization passed: block 1 Q4_K gate-logits weight, [32,4096], 73,728 stored bytes → 524,288 FP32 bytes, finite, CPU-only, 0.234 seconds.
- [x] Next: isolated single-matrix CUDA materialization/release test with peak allocated/reserved memory reporting.


- [x] Single Q4_K matrix CUDA materialization/release passed on GTX 1650: 256 MiB GPU tensor; peak allocated/reserved 256 MiB; both returned to 0 after release.
- [x] Stage all 86 tensors of main block 1 sequentially on CUDA: 1,546,781,440 dequantized GPU bytes; peak allocated 1,546,783,744 bytes; 86/86 staged. Initial release check exposed a 32 MiB Python loop-variable reference; corrected test now deletes it and handles read-only mmap arrays safely.
- [x] Re-run corrected whole-block staging test: 86/86 tensors, 1,546,781,440 GPU bytes; allocation and reserved memory both returned to 0; no NumPy warning.
- [x] Cycle representative blocks 0, 1, and 47 sequentially: stage one block, release it fully, then stage the next; verify no cumulative GPU residency.

- [x] After sequential residency cycle passes, design a single-block forward-operation test with activation/residual buffers accounted for; do not begin full generation pipeline or UI.


### Latest validation — 2026-12-13
- [x] Sequential CUDA residency cycle passed for representative main blocks 0, 1, and 47: 86/86 tensors each; ~1.547 GB GPU weights; allocated/reserved returned to zero after every block; no cumulative residency; 11.742 seconds.
- [x] Cycle all 48 main transformer blocks sequentially, releasing each before staging the next. Keep output aggregate and compact.
- [x] Then design a single-block operation/activation test, accounting for both video and audio activations, residual state, and temporary cross-modal snapshots. Do not start sampler or generation/UI work.


### RAM-safe full-stack test correction — 2026-12-13
- [x] Reviewed Krea 2 LowVRAM LOWVRAM_OPTIMIZATION.md: Windows process working-set trim via psapi.EmptyWorkingSet every 7 completed blocks (tested default), plus final-block trim; distinct from CUDA cache clearing.
- [x] Update the sequential CUDA cycle test to collect Python garbage and trim the Windows working set every 7 completed blocks and at the final boundary; report trim count/support in JSON.
- [x] Rerun the full 48-block cycle only after this correction. Watch system RAM and stop if it approaches the 15.9 GB limit. The previous 15.1 GB run was stopped and is not a pass.


### Full-stack sequential weight lifecycle — PASS (2026-12-13)
- [x] Corrected full 48-block cycle completed: 48/48 blocks staged and released; no cumulative CUDA weight residency.
- [x] Peak allocated/reserved: 1,546,783,744 / 1,547,698,176 bytes; max block GPU weights: 1,546,781,440 bytes.
- [x] Minimum free VRAM while staged: 1,909,194,752 bytes; CUDA baseline allocated/reserved: 0/0.
- [x] Seven Windows working-set trims completed at the configured 7-block interval; runtime 178.074 seconds.
- [x] Add compact JSON progress events to stderr for the next local diagnostic run; keep final aggregate JSON on stdout.
- [x] Map and test one block's actual forward-operation memory: video/audio activations, residuals, attention/FFN intermediates, and pre-cross-attention snapshots. No sampler or UI until this gate is understood and measured.


### Next gate — exact main-block parameter map
- [x] Run `python debugging\\inspect_transformer_block_map.py` (defaults to block 1).
- [x] Verify all 86 parameter names, shapes, GGUF types, module groupings, and mmap-backed views against the known block layout.
- [x] Use the confirmed map and the independently reviewed forward-operation order to design a one-block audio/video operation test. Keep activation geometry configurable; do not invent target token counts or silently choose a production sequence length.
- [x] Measure activation/residual/snapshot/workspace memory and verify block-weight release after execution. No sampler or UI until this is proven.


### Parameter inventory gate — PASS (2026-12-13)
- [x] Block 1: 86 tensors, 14 module groups, expected F32/Q4_K/Q6_K counts, all mmap-backed.
- [x] Confirmed video/audio hidden widths (4096/2048), FFN expansion widths (16384/8192), and asymmetric AV projection dimensions.
- [x] NEXT: Build and run an activation-lifetime diagnostic for one block, with explicit video/audio token-count inputs. Measure modality state, self/text attention intermediates, pre-AV snapshots, directional AV intermediates, FFN expansion tensors, peak allocated/reserved VRAM, and cleanup. Keep synthetic activation tests clearly distinguished from a true numerical model-forward test.
- [x] After activation lifetime behavior is measured, implement and validate actual per-module quantized projection/attention operations. Do not load an entire transformer block's dequantized weights to GPU at once; preserve sequential staging and the available-VRAM guard.


### Conditioning source intake — connector added
- [x] Add user-provided standalone `embeddings_connector.py` to the repository.
- [x] Run syntax/import smoke test in the user's environment.
- [x] Verify the connector block state-dict names/shapes match all 16 GGUF parameters per block for both video and audio connectors.
- [x] Run one connector with actual GGUF weights; verify CPU-staged block → CUDA execution → CPU release, output shape, mask behavior, finite values, and memory cleanup.
- [x] Add the user-provided conditioning entry point as root-level `conditioning_v23.py`.
- [x] Record installed custom llama.cpp layer-capture capability: package version 0.3.17; installed from the user's locally built wheel; `llama_get_gemma3_layer_outputs` is available (`layer_capture=true`). The separate `ziyaad30/custom_llama_cpp_python` repository is reference-only and must not be changed.
- [x] Record Gemma model filename, aggregate projection checkpoint filename/hash, and successful conditioning JSON.
- [x] Run reproducible syntax/import and actual local conditioning tests from this repository; only then mark the complete conditioning stage as repository-validated.


### Activation-lifetime diagnostic — implemented, awaiting local GPU run
- [x] Add `debugging/test_block_activation_lifetime.py`, a configurable synthetic memory-lifetime probe following the reviewed paired video/audio block order.
- [x] Include persistent video/audio states and text-context buffers; video/audio self-attention and text-attention Q/K/V intermediates; simultaneous pre-AV snapshots; both directional AV attention intermediates; and 4x FFN expansion buffers.
- [x] Default diagnostic geometry is explicitly test-only: video=256 tokens, audio=128 tokens, context=1024 tokens. All three counts are configurable; these defaults are not production latent geometry or a clip-duration claim.
- [x] Default to FP16 activations and reserve 1,546,781,440 bytes for the already-measured block-1 FP32 weight footprint, so the test measures activation headroom with a representative active-block residency budget.
- [x] Run locally: `python debugging\\test_block_activation_lifetime.py`.
- [x] Review peak allocated/reserved VRAM, minimum free VRAM, per-stage snapshots, and post-cleanup allocation result. If the default geometry fails, reduce token counts or disable the reservation only for diagnosis; do not silently change the recorded defaults.
- [x] After this synthetic memory gate, implement focused real GGUF-backed module operations and then a genuine one-block numerical forward test. Synthetic memory measurements are not a forward-pass correctness result.


### Conditioning model downloads — required local assets
- [x] Download Gemma 3 12B IT Q3_K_M GGUF from Hugging Face: https://huggingface.co/unsloth/gemma-3-12b-it-GGUF/blob/main/gemma-3-12b-it-Q3_K_M.gguf
- [x] Download the LTX-2.3 distilled embeddings connector safetensors from Hugging Face: https://huggingface.co/unsloth/LTX-2.3-GGUF/blob/main/text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors
- Keep both large model assets local; do not commit model binaries to GitHub. Once downloaded, record their local paths and SHA-256 hashes for reproducible conditioning setup.

### 2026-12-13 — Synthetic activation-lifetime diagnostic PASS
- [x] User ran `debugging/test_block_activation_lifetime.py` successfully on `cuda:0`, GTX 1650 4GB.
- [x] Test-only geometry: video=256 tokens, audio=128 tokens, context=1024 tokens; FP16 activations; reserved block-weight placeholder=1,546,781,440 bytes.
- [x] Peak allocated CUDA memory: 1,583,874,048 bytes.
- [x] Peak reserved CUDA memory: 1,593,835,520 bytes.
- [x] Minimum free VRAM at sampled stage boundaries: 1,856,765,952 bytes.
- [x] After cleanup: allocated=0 bytes; reserved=0 bytes; activation allocations released=true.
- [x] Runtime=0.356 seconds.
- Interpretation: this synthetic lifetime/memory test fits alongside the representative block-weight reservation at the tested geometry. It is not a real GGUF-backed transformer forward and does not validate numerical attention/projection behavior.
- [x] Next: use the confirmed parameter map and memory measurements to implement focused real GGUF-backed module operations, then build a genuine one-block forward validation. Keep activation geometry configurable and explicitly distinguish synthetic memory tests from numerical model execution.


### First real GGUF-backed attention operation — implemented, awaiting local test
- [x] Add `debugging/test_gguf_video_attn1.py`: load only block N's `attn1` tensors from the real GGUF and execute Q/K/V projections, Q/K RMSNorm, scaled-dot-product attention, gated attention, and output projection on CUDA.
- [x] Quantized projection weights are dequantized on CPU and staged to CUDA as FP16 one projection at a time; projection weights are released before staging the next matrix.
- [x] Use configurable synthetic input token count (default 8) with the real checkpoint weights. This is a real-weight attention-core operation test, not a full transformer block forward.
- [x] Report progress, stage memory snapshots, CUDA peak allocated/reserved, finite output, checksum, and cleanup.
- [x] Run locally: `python debugging\\test_gguf_video_attn1.py`.
- [x] Confirm shape/layout handling for quantized matrices, CUDA peak, finite output, and zero-baseline cleanup. If successful, extend the same independently implemented GGUF operation path to RoPE and text attention before AV/FFN integration.


### Attention diagnostic cleanup correction — 2026-12-13
- [x] User's first real GGUF attention-core run produced finite output and completed Q/K/V, SDPA, and gate stages, but final cleanup failed: 9,568,256 CUDA bytes remained allocated against a zero-byte baseline.
- [x] Add `torch.inference_mode()` to the operation runner so this inference-only diagnostic cannot retain autograd state.
- [x] Make cleanup explicit, run garbage collection, synchronize before and after `torch.cuda.empty_cache()`, and measure memory only after synchronization.
- [x] Re-run `python debugging\\test_gguf_video_attn1.py`; confirm output remains finite and allocated bytes return within the 2 MiB baseline tolerance.

### Second attention cleanup run — still unresolved; ownership diagnostic added
- [x] Second run reproduced the same 9,568,256 allocated CUDA bytes after cleanup; output remained finite. `torch.inference_mode()`, explicit local-reference deletion, GC, synchronization and `empty_cache()` did not resolve it.
- [x] Add a bounded post-cleanup inventory of live CUDA tensors using Python GC, reporting only the 12 largest shape/dtype groups and total bytes per group.
- [x] Re-run `python debugging\\test_gguf_video_attn1.py` and use `live_cuda_tensors` to identify the retained allocations before changing cleanup behavior again.


### CUDA allocation owner probe — allocator snapshot
- [x] Third attention diagnostic run: Python GC found no CUDA tensors despite 9,568,256 allocated bytes; its `isinstance` scan also emitted a PyTorch deprecation warning.
- [x] Replace GC scanning with `torch.cuda.memory._snapshot()`; report active allocated blocks, total active bytes, and up to 12 largest blocks with their last four recorded frames. Snapshot failures are reported compactly without hiding the original release failure.
- [x] Use allocator snapshot output to locate the surviving allocation before changing attention execution or cleanup.


### Allocator snapshot result — active blocks identified, stacks not recorded
- [x] Snapshot confirms exactly two active CUDA allocator blocks remain: 8,519,680 bytes and 1,048,576 bytes (total 9,568,256).
- [x] Previous snapshot had no allocation frames because allocator history was not enabled before the allocations.
- [x] Enable bounded CUDA allocator history before baseline and execution (`max_entries=20000`, stack/context recording) so the next snapshot can attribute the two active blocks.
- [x] Rerun and inspect allocation frames; do not assume these blocks are tensors or harmless library workspaces until attribution is available.


### Attention cleanup — distinguish cold CUDA initialization
- [x] Allocator history points both retained blocks (8,519,680 and 1,048,576 bytes) to the first real GGUF Q projection call, not to the final cleanup lines.
- [x] Warm up and release one real to_q GEMM before taking the measured baseline; retain the strict warmed-baseline release assertion and reset peak counters after warmup.
- [x] Re-run the attention diagnostic. Confirm whether the measured attention operation returns to the warmed baseline and whether active allocation bytes remain stable.
- [x] Record target hardware/dtype constraint: GTX 1650 4 GB; validate precision per component. VAE may need FP32 where FP16 is unsupported or unsuitable.


### Real video self-attention core — PASS (2026-12-13)
- [x] Real GGUF-backed `attn1` Q/K/V projections, Q/K RMSNorm, CUDA SDPA, learned gate, and output projection passed on NVIDIA GTX 1650 4GB using FP16 attention activations.
- [x] Finite output `[1,8,4096]`; peak allocated/reserved 43,393,024 / 56,623,104 bytes; warmed-baseline cleanup passed (after cleanup 9,568,256 bytes vs warmed baseline 9,633,792 bytes).
- [x] Add and validate the video split-RoPE path and latent patch-coordinate diagnostic; extend real GGUF execution to text cross-attention.
- [x] Extend to bidirectional AV cross-attention and FFN before claiming a real paired-stream block forward.
- **Precision constraint:** choose and validate dtype per component. FP16 attention pass on GTX 1650 does not imply FP16 VAE support; VAE may require FP32. Do not impose a global FP16 policy.

 
### Video split-RoPE implementation — awaiting local validation
- [x] Add independently authored split-RoPE frequency generation and application for video attention.
- [x] Add a standalone shape/finiteness/norm/identity diagnostic.
- [x] Integrate RoPE into the GGUF-backed video self-attention diagnostic before SDPA.
- [x] Run `python debugging\\test_ltx_video_rope.py` on the GTX 1650.
- [x] Run `python debugging\\test_gguf_video_attn1.py` and verify finite output, warmed-baseline cleanup, and peak VRAM with RoPE enabled.
- [x] Confirm exact production video patch-coordinate construction/configuration before treating this synthetic position grid as model-faithful.

 
### Video split-RoPE — equation ordering correction; rerun required
- [x] User-side first run passed on GTX 1650: finite output, norm error 0.001708, identity error 0.0; integrated GGUF attention finite and warmed-baseline cleanup passed.
- [x] Audit frequency flatten order against the pinned public LTX math. Corrected from axis-major to required [token, frequency, axis].
- [x] Add equation-level cosine/sine reference check to the standalone RoPE test.
- [x] Correct integrated diagnostic metadata so it reports RoPE applied and only lists text attention, AV cross-attention, FFN, and block modulation as omitted.
- [x] Rerun python debugging\test_ltx_video_rope.py and confirm frequency_reference_max_error is below 0.001.
- [x] Rerun python debugging\test_gguf_video_attn1.py and confirm rope_applied=true, finite output, warmed-baseline cleanup, and peak VRAM.
- [x] Independently derive actual video patch interval construction from latent geometry/patchification; synthetic position coordinates are not production parity.

 
### Video RoPE — latent patch coordinate generation added
- [x] Derive frame/height/width patch token ordering and [start,end) bounds from the standard patchifier contract.
- [x] Implement scale mapping, causal first-frame temporal correction, and FPS-to-seconds conversion.
- [x] Test coordinate bounds and frame-major / row-major / column-major token order on a small 2×2×2 latent grid.
- [x] Switch GGUF-backed attention diagnostic from the synthetic one-axis grid to latent-geometry patch coordinates.
- [x] Rerun standalone RoPE and GGUF self-attention diagnostics after frequency-order and coordinate-generation changes.
- [x] Verify the actual GGUF model config's VAE scale factors / any patchifier overrides before production integration.

 
### Video text cross-attention module — implementation added; local test pending
- [x] Generalize GGUF attention diagnostic to select attn1 or attn2.
- [x] Implement Q from video tokens and K/V from a separate text-context activation for attn2.
- [x] Preserve Q/K RMSNorm, optional gated attention, output projection, warmed CUDA baseline, and release checks.
- [x] Keep RoPE on attn1 only; attn2 text cross-attention does not use RoPE.
- [x] Run corrected attn1 with RoPE and latent patch positions after the frequency-order fix.
- [x] Run attn2 with 1024 context tokens: finite output and warmed-baseline cleanup passed on GTX 1650.
- [x] Add and run the focused video prefix diagnostic for block AdaLN, residuals, self-attention and text cross-attention.


### 2026-12-13 — Corrected video attention diagnostics PASS
- [x] Standalone split-RoPE passed on GTX 1650: frequency-reference error 0.0; latent-coordinate error 0.0; finite FP16 output; norm error 0.0018253; center identity error 0.0.
- [x] Real GGUF-backed video self-attention (attn1) passed with split RoPE and latent patch-grid coordinates; output finite; warmed CUDA cleanup passed; peak allocated/reserved 43,393,024 / 56,623,104 bytes.
- [x] Real GGUF-backed video text cross-attention (attn2) passed with 1024 context tokens; output finite; warmed CUDA cleanup passed; peak allocated/reserved 68,427,776 / 77,594,624 bytes.
- [x] Both attention module tests release measured allocations to the warmed baseline. The persistent 9,568,256-byte CUDA allocation is the previously attributed first-GEMM backend allocation and is excluded by warming before measurement.
- [x] Run `debugging/test_gguf_video_block_prefix.py`: real GGUF attn1/attn2 weights and actual block scale_shift_table/prompt_scale_shift_table; synthetic video/context/timestep activations; video self-attention AdaLN + gated residual; then text cross-attention query/KV AdaLN + gated residual.
- [x] Confirmed output [1,8,4096], finite values, warmed-baseline cleanup, and measured peak CUDA memory on GTX 1650: peak allocated/reserved 77,668,864 / 92,274,688 bytes; runtime 2.142 seconds; checksum 801.120361.
- [x] Extend the audio stream with real GGUF audio self/text attention, then integrate bidirectional AV cross-attention and both FFNs before claiming a full paired-stream block forward.


### Video block-prefix diagnostic — PASS (2026-12-13)
- [x] User ran `debugging/test_gguf_video_block_prefix.py` successfully on NVIDIA GTX 1650 4GB.
- [x] Real GGUF block-1 self-attention and text cross-attention weights plus actual block modulation tables executed sequentially: video self-attention AdaLN + gated residual, then text cross-attention query/KV AdaLN + gated residual.
- [x] Deterministic synthetic video tokens, text context, and timestep modulation; output `[1,8,4096]`, finite; checksum 801.120361.
- [x] Peak CUDA allocated/reserved: 77,668,864 / 92,274,688 bytes; warmed-baseline cleanup passed; runtime 2.142 seconds.
- [x] Extend the independently implemented real-weight path to audio self-attention and audio text cross-attention; then implement bidirectional AV cross-attention and both FFNs. This is still a video-only block prefix, not a full transformer block.


### VAE checkpoints — required local assets
- [x] Download the LTX-2.3 distilled audio VAE checkpoint: https://huggingface.co/unsloth/LTX-2.3-GGUF/blob/main/vae/ltx-2.3-22b-distilled_audio_vae.safetensors
- [x] Download the LTX-2.3 distilled video VAE checkpoint: https://huggingface.co/unsloth/LTX-2.3-GGUF/blob/main/vae/ltx-2.3-22b-distilled_video_vae.safetensors
- Keep both large VAE checkpoint files local; do not commit model binaries to GitHub. After downloading, record local paths and SHA-256 hashes. Validate audio and video VAE dtype support independently on the GTX 1650; do not assume FP16 works for either component.


### Audio block-prefix diagnostic — implemented, awaiting local CUDA run (2026-12-13)
- [x] Add `debugging/test_gguf_audio_block_prefix.py` using the actual block's `audio_attn1`, `audio_attn2`, `audio_scale_shift_table`, and `audio_prompt_scale_shift_table` GGUF tensors.
- [x] Implement audio 1D split-RoPE using causal AudioPatchifier time bounds in seconds, 16 kHz sample rate, 160-sample hop, latent downsample factor 4, theta 10000, and model default max position 20.
- [x] Execute audio self-attention AdaLN + RoPE + gated residual, then audio text cross-attention query/KV AdaLN + gated residual. Activations/context/timestep modulation are synthetic; all attention and modulation weights are real GGUF tensors.
- [x] User ran `python debugging\\test_gguf_audio_block_prefix.py` successfully on NVIDIA GTX 1650 4GB.
- [x] Confirmed finite output `[1,8,2048]`, causal audio position/RoPE path, warmed-baseline cleanup, and peak CUDA allocated/reserved on GTX 1650: peak allocated/reserved 35,262,976 / 44,040,192 bytes; runtime 0.965 seconds; checksum 167.591629.
- [x] Implement the bidirectional AV cross-attention diagnostic using pre-cross snapshots and per-modality AdaLN; local CUDA validation is pending. Next: run it, then implement video/audio FFNs.


### Audio block-prefix diagnostic — PASS (2026-12-13)
- [x] User ran `debugging/test_gguf_audio_block_prefix.py` successfully on NVIDIA GTX 1650 4GB.
- [x] Actual GGUF block-1 `audio_attn1` / `audio_attn2` projection, norm and optional gate weights plus audio modulation tables executed sequentially; deterministic synthetic audio tokens, text context and timestep modulation.
- [x] Audio 1D split-RoPE used causal AudioPatchifier bounds; output `[1,8,2048]`, finite; checksum 167.591629.
- [x] Peak CUDA allocated/reserved: 35,262,976 / 44,040,192 bytes; warmed-baseline cleanup passed; runtime 0.965 seconds.
- [x] Implement and test bidirectional AV cross-attention from pre-cross snapshots; then both FFNs. Current video and audio prefixes are separate diagnostics, not yet one paired-stream block.


### Bidirectional AV cross-attention diagnostic — PASS (2026-12-13)
- [x] Add `debugging/test_gguf_bidirectional_av_cross_attention.py` using actual GGUF `audio_to_video_attn`, `video_to_audio_attn`, and both 5-row AV scale/shift/gate tables.
- [x] Implement A2V and V2A projections, Q/K RMSNorm, separate temporal RoPE for query and key positions, optional head gates, output projections, per-modality AdaLN and gated residuals.
- [x] Preserve simultaneous bidirectional semantics: both directions use the same pre-cross video/audio activation snapshots; V2A must not consume the A2V-updated video state.
- [x] User ran `python debugging\\test_gguf_bidirectional_av_cross_attention.py` successfully on GTX 1650.
- [x] Verified actual projection/table shapes, finite video/audio outputs, warmed-baseline cleanup, and peak CUDA memory on GTX 1650. Cross-timestep modulation and temporal positions remain synthetic; production preprocessing is not yet validated.
- [x] Add video and audio FFN real-weight diagnostic (`debugging/test_gguf_video_audio_ffn.py`).
- [x] User ran `debugging\\test_gguf_video_audio_ffn.py` successfully on GTX 1650; both real-weight modality FFNs produced finite outputs and passed warmed-baseline cleanup.
- [x] Add `debugging/test_gguf_integrated_paired_stream_block.py` to execute the full reviewed paired-stream block order using actual block GGUF weights and synthetic conditioning.
- [x] User-run integrated block-1 diagnostic passed on GTX 1650 using real GGUF weights, finite outputs at every stage, and warmed-baseline cleanup.
- [x] Run integrated diagnostic on representative edge/interior blocks (0, 24, 47), then implement sequential real-weight block execution with activation persistence and strict GPU-weight release. VAE remains deferred.

### 2026-12-13 — Bidirectional AV cross-attention diagnostic PASS
- User ran `debugging/test_gguf_bidirectional_av_cross_attention.py` successfully on NVIDIA GTX 1650 4GB. Both A2V and V2A used actual block-1 GGUF attention projections, Q/K norms, optional gates, output projections, and AV scale/shift tables. Both directions consumed the same pre-cross snapshots.
- Output shapes: video `[1,8,4096]`, audio `[1,8,2048]`; both finite. Peak allocated/reserved: 26,850,304 / 39,845,888 bytes. Warmed-baseline cleanup passed at 9,576,448 allocated bytes. Runtime 1.228 seconds.
- AV timestep modulation and temporal positions remain synthetic. The test validates the attention path and simultaneous snapshot semantics, not the production AV conditioning preprocessor.
- Added `debugging/test_gguf_video_audio_ffn.py` to test both actual GGUF FFNs with block AdaLN rows 3:6, RMSNorm, tanh-approximate GELU, and gated residuals. Expected outputs are video `[1,8,4096]` and audio `[1,8,2048]`.
- Next local check: `python debugging\\test_gguf_video_audio_ffn.py`. If it passes, combine all video/audio attention, bidirectional AV cross-attention, and FFN stages into a single paired-stream block diagnostic. Do not start sampler/generation/UI yet; VAE remains deferred.


### 2026-12-13 — Video and audio FFN diagnostics PASS
- User ran `debugging/test_gguf_video_audio_ffn.py` successfully on NVIDIA GTX 1650 4GB using real block-1 GGUF FFN projection weights and scale/shift tables.
- Video and audio outputs were finite with shapes `[1,8,4096]` and `[1,8,2048]`. Both FFN paths executed AdaLN, tanh-approximate GELU, output projection, and gated residual.
- Peak CUDA allocated/reserved: 144,777,216 / 159,383,552 bytes. Post-cleanup allocated/reserved: 9,601,024 / 25,165,824 bytes; warmed-baseline cleanup passed. Runtime 3.392 seconds.
- All five major operation groups now have individual real-weight diagnostics: video self/text attention, audio self/text attention, bidirectional AV cross-attention, and both FFNs. These remain separate tests; a combined full paired-stream block forward has not yet passed.
- Next: build one integrated block diagnostic that preserves video/audio activations through the complete reviewed order and uses simultaneous pre-cross snapshots. Keep synthetic timestep/context inputs explicitly identified. Validate per-stage output finiteness, peak VRAM, and warmed-baseline cleanup. No sampler/UI or VAE work until this integrated block foundation is proven.


### 2026-12-13 — Integrated paired-stream block diagnostic added
- Added `debugging/test_gguf_integrated_paired_stream_block.py`. It composes the individually validated real-weight operations into one block-1 forward: video self-attention, video text cross-attention, audio self-attention, audio text cross-attention, simultaneous A2V/V2A cross-attention from pre-cross snapshots, video FFN, and audio FFN.
- The diagnostic keeps both modality residual streams alive through the complete block, validates every stage for finite values, records per-stage CUDA allocated/reserved/free memory, reports peak allocator stats, and checks warmed-baseline cleanup.
- Uses actual GGUF attention/FFN projections and block modulation tables. Text contexts, token activations, timestep modulation, and cross-timestep inputs are synthetic. Video self-attention uses the configurable latent patch grid; AV video temporal intervals repeat each frame interval across its spatial patches.
- Default geometry remains diagnostic only: 2 frames × 2 latent rows × 2 latent columns (8 video tokens), 8 audio tokens, and 1024 text-context tokens. This is not a production geometry or a complete generation pipeline.
- User-run GTX 1650 validation is pending. Command: `python debugging\\test_gguf_integrated_paired_stream_block.py`. Do not start sampler/UI or VAE work until this integrated block passes and sequential block execution is established.


### 2026-12-13 — Integrated paired-stream block-1 test passed
- User-run `debugging/test_gguf_integrated_paired_stream_block.py` passed on NVIDIA GTX 1650 with actual block-1 GGUF weights.
- All seven stages completed in reviewed order: video self-attention, video text cross-attention, audio self-attention, audio text cross-attention, simultaneous bidirectional AV cross-attention, video FFN, audio FFN.
- Both output streams were finite with shapes `[1,8,4096]` and `[1,8,2048]`. Per-stage checks passed. Peak CUDA allocated memory was 157,529,600 bytes; peak reserved was 234,881,024 bytes. After cleanup: 9,609,216 allocated bytes versus 23,262,720-byte warmed baseline; allocation-release assertion passed. Elapsed 5.548 seconds.
- This validates one integrated block with real block weights, not production conditioning or the 48-block model. Synthetic activations, text contexts and timestep modulation remain.
- Next: repeat at blocks 0, 24 and 47 to cover edge/interior tensor layouts. Then implement sequential all-48-block forward with CPU-resident GGUF weights, one active GPU block at a time, and persistent video/audio activations. Continue to defer sampler/UI and VAE.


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


### 2026-12-13 — Sequential paired-stream full run PASS; conditioning stage opened
- User ran the sequential paired-stream diagnostic across all 48 real GGUF blocks on the GTX 1650 4GB. PASS: finite video/audio outputs, per-block GPU weight release and final cleanup. Peak allocated/reserved CUDA: 158,184,960 / 234,881,024 bytes; minimum free VRAM: 3,203,137,536 bytes; max process RSS: 2,631,192,576 bytes; minimum system available RAM: 2,100,330,496 bytes; elapsed 186.543 s.
- Step 1 (sequential block streaming foundation) is complete. Inputs, text contexts and timestep/AV conditioning in that diagnostic remain synthetic.
- Step 2 begins with the existing LTX-2.3 conditioning implementation relocated unchanged into `conditioning/conditioning_v23.py` and `conditioning/embeddings_connector.py`.
- Added diagnostics: `test_conditioning_imports.py`, `test_gemma_feature_capture.py`, `test_av_connector.py`, and `test_conditioning_v23.py`. These cover package imports, real Gemma layer capture, each real GGUF AV connector independently, and complete real text-conditioning output. Local hardware runs are pending.
- Next: run package import smoke, then Gemma feature capture, then video and audio connectors individually, then full conditioning. Do not start sampler/UI/VAE work until real text conditioning and transformer integration are validated.


### Local model paths configured — 2026-12-13
- [x] Add `management/settings.py` as the single local path configuration used by the conditioning diagnostics.
- [x] Configure the currently available Gemma 3 12B IT Q3_K_S GGUF (temporary until the user obtains Q3_K_M): `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\clip\\gemma-3-12b-it-Q3_K_S.gguf`.
- [x] Configure the distilled embeddings connector aggregate projection: `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\clip\\ltx-2.3-22b-distilled_embeddings_connectors.safetensors`.
- [x] Configure the LTX-2.3 distilled Q4_K_M transformer GGUF path already used for the streaming diagnostics.
- [x] Update Gemma capture, AV connector, and end-to-end conditioning tests to use these defaults; command-line overrides remain available.
- [x] Obtain and configure the video and audio VAE checkpoint paths. They are required to establish the correct initial empty latent tensors for the first T2V run, even though VAE decoding is deferred.
- [x] Run the conditioning tests locally in order; the configured Windows paths are not accessible from the GitHub environment.


### VAE checkpoints located — 2026-12-13
- [x] Add `VIDEO_VAE` and `AUDIO_VAE` to `management/settings.py` using the user's exact local paths.
- [x] Inspect both VAE checkpoint metadata and tensor inventories; determine supported dtype, latent channels, spatial/temporal compression, audio compression and required initial latent shapes.
- [x] Add focused VAE metadata/shape diagnostics before implementing initial empty T2V latents. Do not assume FP16 compatibility; validate each VAE component's dtype requirements independently.


### VAE source review and memory-safe metadata first — 2026-12-13
- [x] Locate and review the user's standalone video and audio VAE implementations under `VAE/`.
- [x] Confirm `management/settings.py` already points to the matching video and audio checkpoint filenames under the configured model root; no path change required.
- [x] Add `debugging/inspect_vae_metadata.py`: reads safetensors metadata, tensor names/shapes/dtypes and estimated payload sizes without loading tensor payloads or allocating CUDA memory.
- [x] Run `python debugging\\inspect_vae_metadata.py`; use the compact JSON to verify checkpoint configs, tensor inventories and the model's actual latent geometry before creating initial T2V latent tensors.
- [x] Use the existing standalone VAE wrappers as the source of truth; do not duplicate their VAE logic or load either full VAE merely to infer latent shapes.
- [x] Review audio VAE runtime residency before any inference test: current wrapper moves the complete FP32 audio model to CUDA. Do not run it on the GTX 1650 until its memory behavior is addressed.
- [x] Replace the memory-heavy all-eight-block FP32 connector loader with one-block-at-a-time GGUF dequantization and execution. Only the learned registers and current block are materialized; each block is released before loading the next. Per-tensor CPU dequantization is capped at 320 MiB, and CUDA execution through the old all-block forward path is rejected.
- [x] Initial video connector run passed all eight real GGUF blocks: output `[1,1024,4096]`, finite, peak CUDA allocated/reserved 1,033,896,448 / 1,136,656,384 bytes. That run exposed missing Windows per-block working-set trimming and a read-only NumPy register warning; its result does not validate the corrected cleanup path.
- [x] Reran `debugging/test_av_connector.py` for video after the writable-array and cleanup changes: all 8 real GGUF blocks passed; output `[1,1024,4096]`, finite, peak allocated/reserved 1,033,896,448 / 1,136,656,384 bytes, 17.421 s; no NumPy non-writable warning. The run reported the two configured trim events after block indices 6 and 7.
- [x] Reran `debugging/test_av_connector.py --modality audio`: all 8 real GGUF blocks passed; output `[1,1024,2048]`, finite, peak allocated/reserved 320,406,016 / 396,361,728 bytes, 7.248 s.
- [x] Video and audio streamed connector validation complete; both use one-block-at-a-time loading and do not retain the full connector.
- [x] NEXT: Run `debugging\\test_conditioning_v23.py` from PyCharm. Verify real Gemma capture + real aggregate projection + both real streamed connectors produce finite CUDA AV context `[1,1024,6144]` and a boolean attention mask `[1,1024]`.
- [x] Keep Gemma feature capture marked as passed; do not repeat it unless the implementation changes.


### T2V latent geometry — diagnostic added (2026-12-13)
- [x] Add `debugging/inspect_t2v_latent_geometry.py`: reads only VAE safetensors metadata; does not instantiate either VAE, load tensor payloads, import PyTorch, or allocate CUDA memory.
- [x] User ran the 73-frame, 24-FPS, 512x288 geometry diagnostic; video `[1,128,10,9,16]` / 1,440 tokens and audio `[1,8,76,16]` / 76 tokens.
- [x] Audit the exact causal RoPE bounds and VAE decode lengths: video decodes to 73 frames with `[0,3.041667]` second support; audio decodes to 301 mel frames / 3.01 seconds with `[0,3.01]` second support. The last video frame timestamp is 3.0 seconds. Different token counts are expected; the source-derived end-support delta is -31.667 ms for audio relative to video frame-count duration.
- [x] Geometry diagnostic now reports per-modality temporal bounds and decoded lengths, with defaults for PyCharm Run (73 frames, 24 FPS, 512x288); optional CLI overrides remain.
- [x] Verify AV cross-attention wiring against the pinned LTX architecture: independent 1D temporal RoPE on query/key sides, full cross-sequence attention, no pairwise temporal mask, and shared pre-cross snapshots in both directions. The per-query cross-attention perturbation gate is not a temporal mask.
- [x] Extend the geometry diagnostic to report production query/KV lengths and logical QK pair counts for both AV directions.
- [x] Derive the T2V initial latent shapes, patchification order, transformer activation dtype policy, and source timestep/AdaLN equations. Keep the Video VAE FP32 compute policy unchanged.
- [x] Run `debugging/test_gguf_transformer_input_projection.py`: both real projections passed with finite FP16 outputs at 73 frames / 24 FPS / 512x288 (53 MB peak CUDA allocation).
- [x] Run `debugging/inspect_gguf_adaln_map.py`: 338 exact AdaLN/table tensors inventoried; prompt AdaLN resolves to the model's default `True` and its real weights/tables are present.
- [x] Derive all eight standalone AdaLN module shapes, sinusoidal embedding math, prompt sigma path, AV receiving-timestep scale/shift path, and opposite-modality sigma gate path from the pinned architecture and exact GGUF tensor map.
- [x] Run `debugging/test_gguf_adaln_timestep.py` from PyCharm after the activation-order correction. All eight real AdaLN MLPs passed with `linear_1 -> SiLU -> linear_2 -> SiLU -> final linear`; outputs and combined block-1 table shapes were finite/correct. Peak CUDA allocation: 311,713,792 bytes.


### 2026-12-13 — End-to-end real text conditioning PASS
- [x] User ran `debugging/test_conditioning_v23.py` successfully on the GTX 1650.
- [x] Real Gemma-3-12B layer capture, real aggregate projection checkpoint, and real video/audio connector weights were all used.
- [x] Video connector executed on CUDA with one-block-at-a-time weights; output `[1,1024,4096]`.
- [x] Audio connector executed on CUDA with one-block-at-a-time weights; output `[1,1024,2048]`.
- [x] Final AV context is finite FP32 CUDA `[1,1024,6144]`; attention mask is `[1,1024]`.
- [x] End-to-end conditioning runtime: 46.706 seconds. Both connector streams execute all 8 real blocks.
- [x] Text-conditioning gate is complete. Do not repeat Gemma capture, connector, or conditioning tests unless their implementation changes.
- [x] NEXT: integrate the real conditioning output into the existing sequential paired-stream transformer diagnostic, replacing synthetic text contexts and masks. Keep latent/token geometry explicit and configurable; verify real conditioned execution through representative paired blocks before attempting a full conditioned 48-block pass.
- [x] No sampler, generation pipeline, or UI until the real conditioning-to-transformer integration is validated. Preserve all established streaming, memory-trim, and dtype policies.

### Real text-conditioning → paired-stream integration
- [x] Add `debugging/test_conditioned_paired_stream.py` as a PyCharm Run-button entry point; it defaults to real conditioning and representative blocks 0, 1, 24, and 47. The original synthetic diagnostic remains unchanged by default and retains its full 48-block run.
- [x] Reuse the already-open transformer GGUF reader for Gemma conditioning and stream the real 8-block video/audio connectors without opening a second GGUF reader.
- [x] Split the returned `[1,1024,6144]` AV context on the feature axis into video `[1,1024,4096]` and audio `[1,1024,2048]`, then cast to the existing FP16 transformer activation dtype.
- [x] Validate the boolean text attention mask and require every position to be valid before passing contexts to the existing unmasked text cross-attention calls.
- [x] User-run representative real-conditioned paired blocks (0, 1, 24, 47) via PyCharm: PASS; finite outputs, 158,184,960-byte peak CUDA allocation, 63.922 seconds.
- [x] Full real-conditioned 48-block traversal passed on GTX 1650; result and resource metrics are recorded in `dev_notes.md`.
- No sampler, VAE, generation, or UI work until the conditioned transformer gate passes.


### 2026-12-13 — Real-conditioned 48-block traversal PASS
- [x] Run `debugging/test_conditioned_paired_stream.py` from PyCharm with no arguments. All 48 real GGUF paired blocks completed with real Gemma capture, aggregate projection, and streamed connector weights.
- [x] Verify finite video/audio outputs `[1,8,4096]` and `[1,8,2048]`; all 48 blocks completed; per-boundary GPU weight release and final cleanup passed.
- [x] Record resource measurements: peak allocated/reserved 158,184,960 / 226,492,416 bytes; minimum free VRAM 3,211,526,144 bytes; max process RSS 1,929,314,304 bytes; minimum available RAM 6,457,421,824 bytes; 7 working-set trims; 226.337 seconds.
- [x] VAE metadata inspection passed for both configured checkpoints; inventory and architecture are recorded in `dev_notes.md`.
- [x] After metadata validation, audit the existing standalone VAE wrappers for exact latent initialization/decode contracts. Preserve Video VAE FP32 compute on SM75. Redesign Audio VAE residency before any inference test; do not move the complete FP32 audio model to CUDA on the GTX 1650.
- [x] Do not start sampler, generation, or UI until the actual initial latent, position, and timestep/AdaLN input contracts are integrated and validated.


### 2026-12-13 — VAE metadata and staged Audio VAE decode PASS
- [x] Run metadata-only inspection for both configured checkpoints. Video: 170 BF16 tensors / 1.452 GB; audio: 1,329 BF16 tensors / 365 MB. Record exact config/latent contracts in `dev_notes.md`.
- [x] Audit Video VAE runtime: retain CPU checkpoint residency, stage encoder/decoder independently, and preserve FP32 compute on GTX 1650 SM75.
- [x] Redesign Audio VAE runtime so checkpoint tensors load directly into CPU model parameters and only the active autoencoder OR vocoder is staged on CUDA. Preserve FP32 compute, latent normalization, causal decode, and waveform crop semantics.
- [x] Add and run `debugging/test_audio_vae_decode.py` against the real checkpoint: latent `[1,8,76,16]`, finite waveform `[1,2,144480]` at 48 kHz, all 1,329 tensors CPU-loaded, both components offloaded after decode.
- [x] Audio decode peak CUDA allocated/reserved: 1,157,130,240 / 1,222,639,616 bytes; post-decode: 9,830,400 / 52,428,800 bytes.
- [x] Add and run `debugging/test_video_vae_decode.py` against the real checkpoint: latent `[1,128,10,9,16]`, exact finite output `[1,73,288,512,3]`, 170 tensors CPU-resident, decoder offloaded, FP32 compute preserved.
- [x] Video decode peak CUDA allocated/reserved: 3,199,395,328 / 3,755,999,232 bytes; CUDA allocated/reserved after close: 0 / 0; runtime 16.206 seconds.
- [x] Record Video VAE process RSS after decode 4,278,304,768 bytes and system available RAM 2,280,505,344 bytes; monitor RAM pressure in future integration.
- [x] Add `debugging/test_transformer_input_preparation.py`: real-shaped FP16 Gaussian latents, real GGUF input projections, production RoPE positions, all eight real timestep/AdaLN paths, and learned block-table combination. No Gemma, VAE, or transformer block is loaded.
- [x] Run `python debugging\\test_transformer_input_preparation.py`: real Gaussian latent inputs, GGUF projections, production RoPE and all eight real AdaLN paths passed on GTX 1650; exact metrics are recorded in `dev_notes.md`. Test sigmas were routing probes only, not a sampler schedule.
- [x] Add `debugging/test_real_input_conditioned_paired_blocks.py`: integrates real Gaussian latent preparation, real GGUF input projections, production RoPE, all eight real AdaLN paths, real Gemma/projection/connector context, real prompt AdaLN, and real paired-block execution. Conditioning runs in a spawned child process that exits before the transformer GGUF reader opens, so `llama_cpp_python` is not resident during transformer execution.
- [x] Representative full-geometry blocks 0, 24 and 47 passed with real Gaussian latents, real input projections, production RoPE, all eight real AdaLN paths, real Gemma/projection/connector conditioning, real prompt AdaLN, and real GGUF block weights.
- [x] Conditioning child exited before transformer reader open; `llama_cpp` absent from transformer process. All three outputs finite; block weights released at every boundary; CUDA cleanup passed.
- [x] NEXT: run the updated all-48-block diagnostic: `python debugging\\test_real_input_conditioned_paired_blocks.py`. It emits compact JSON progress to stderr every six blocks and one final JSON result to stdout.
- [x] Only after all 48 real-input/real-conditioned blocks pass, derive and validate the actual denoising/scheduler contract. No sampler, generation pipeline, or UI before that.


## Reusable video_pipeline — progress and lifecycle

- [x] Build a professional, reusable `video_pipeline` that orchestrates the complete five-stage lifecycle in the exact order defined above: VAE encode → Gemma conditioning → transformer sampling → Video VAE decode → Audio VAE decode.
- [x] Enforce strict non-overlap: each heavyweight model/runtime must be completely unloaded and verified closed before the next stage is allowed to load. CPU-resident model weights still count as resident; only required intermediate data tensors may survive between stages.
- [x] Keep the pipeline independent of the UI so it can be called from scripts, tests, and a future application. Make inputs, output destinations, generation settings, and runtime dependencies explicit; do not rely on hidden global state.
- [x] Provide a `progress_callback` invoked after every transformer block execution for every sampler step — one progress event per **(step, block)** pair. Do not report only once per step or once per full 48-block pass.
- [x] Define a stable structured progress payload with at least: stage name, event type, current step / total steps, current block / total blocks, completed block-step pairs / total block-step pairs, fractional progress, elapsed time, and a concise status. Include stage-level events for loading, execution, unloading, and completion.
- [x] Ensure progress is monotonic and correctly counts all configured sampler steps × all transformer blocks; never hard-code or cap the step count. Reject non-positive step counts only. Required validation sweep: every integer step count from 1 through 20 inclusive; 20 is not a sampler maximum, and arbitrary positive counts above 20 must remain accepted.
- [x] Keep callback overhead low; callbacks must not retain tensors, model objects, or block weights. A callback exception or cancellation request must trigger deterministic cleanup of the active stage before propagating/returning.
- [x] Add focused tests for callback event ordering/count, progress arithmetic, multiple step counts, callback exceptions/cancellation, and verified unload between every pipeline stage.
- [x] Add a small fake-component orchestration test to validate the pipeline lifecycle without loading model checkpoints, then a real-checkpoint integration test after the transformer input and sampling gates are complete.
- [x] Do not start full pipeline implementation until real initial latents, production positions/timestep/AdaLN inputs, and transformer sampling contracts are validated. This is a roadmap requirement, not permission to bypass current gates.


### 2026-12-13 — Real-conditioned 48-block traversal PASS; sampler contract confirmed
- [x] Run the all-48-block production-input / real-conditioned paired-block diagnostic on the GTX 1650. All 48 real blocks completed; output finite; per-block weight release and conditioning-process isolation passed.
- [x] Record result: elapsed 284.579 seconds; CUDA peak allocated/reserved 306,931,200 / 421,527,552 bytes; minimum free VRAM 3,016,491,008 bytes; cleanup allocated/reserved 9,568,256 / 23,068,672 bytes; system available RAM 7,285,452,800 bytes.
- [x] Review upstream Lightricks LTX-2.3 distilled sampling contract: fixed 8-step sigma schedule [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]; single conditioned transformer pass per step; no CFG; ordinary Euler sampler for LTX-2.3 (ancestral switch is for 2.5+).
- [x] Confirm output contract: model produces video/audio velocity tensors; convert each to x0 = sample - sigma * velocity, then Euler-update each latent from sigma to sigma_next. This confirms the sampler math, not yet our GGUF output-head implementation.
- [x] NEXT: run `python debugging\\inspect_transformer_output_head.py` and return the compact JSON. Implement the exact real GGUF final output heads (norm, timestep scale/shift, projection) using discovered names/shapes/types, then validate finite video/audio velocity and x0 outputs.
- [x] After output-head validation, implement a single real joint video/audio Euler denoising step and verify both latent states change, remain finite, and use the correct current/next sigma values. Then expand to the canonical 8-step distilled schedule.
- [x] Keep CFG disabled for the distilled path. Do not use the 2.5+ ancestral sampler for this 2.3 checkpoint.


### 2026-12-13 — Output-head diagnostic added
- [x] Inventory real GGUF video/audio output-head tensors and confirm their F32 shapes.
- [x] Confirm upstream output-head ordering: retrieve timestep embedding (linear_2 output before the modulation SiLU), add learned two-row table (shift row 0, scale row 1), non-affine LayerNorm, affine modulation, then projection.
- [x] Run `python debugging\\test_real_gguf_output_heads_euler.py` to validate both real output heads and Euler arithmetic with synthetic hidden states.
- [x] Integrate validated output heads into the real 48-block traversal; preserve initial video/audio samples, use sigma 1.0 -> 0.99375, produce real velocity predictions, x0 and next latents, and verify both modalities change and remain finite. This is the first actual denoising-step gate.
- [x] After the first real joint step passes, implement and test the full canonical eight-step distilled schedule. CFG remains disabled.


### 2026-12-13 — First real denoising-step gate
- [x] Add real output-head and timestep-embedding execution after the 48-block traversal.
- [x] Retain original video/audio samples and verify correct velocity unpatchification to the production latent shapes.
- [x] Add the first canonical joint Euler update (sigma 1.0 → 0.99375), checking both modalities change and remain finite; CFG off.
- [x] Run `python debugging\\test_real_input_conditioned_paired_blocks.py` and inspect final JSON plus cleanup memory.
- [x] If the first real step passes, implement the full canonical eight-step distilled schedule and validate arbitrary positive step counts without an artificial upper cap.


### 2026-12-13 — Real first joint denoising step PASS; multi-step sampler gate
- [x] Execute all 48 real paired blocks with real input preparation, real Gemma conditioning, real output heads and a real first joint Euler update. Both modalities changed and remained finite; CUDA cleanup passed.
- [x] Implement repeated latent re-projection, sigma-dependent AdaLN/timestep embeddings, output heads and joint Euler updates for every sampler interval.
- [x] Preserve the exact canonical 8-step distilled schedule by default; provide piecewise-linear schedule resampling for arbitrary positive step counts, with no upper cap and rejection of non-positive values.
- [x] Add per-step/block progress accounting and per-step finite/update checks.
- [x] Add checkpoint-free schedule tests covering 1, 2, 8, 20, 21, 40 and 100 steps, plus invalid non-positive values.
- [x] Run `python debugging\\test_distilled_sigma_schedule.py`: PASS for 1, 2, 8, 20, 21, 40 and 100 steps; exact canonical eight-step schedule and non-positive rejection passed.
- [x] Run `python debugging\\test_real_input_conditioned_paired_blocks.py`. Set the top-level `TEST_STEPS` value in that file to an integer from 2 through 8; default is 2. No step-count command-line argument is used.
- [x] Inspect both step summaries, 96 block-step pairs and cleanup memory for the default 2-step run. Only increase `TEST_STEPS` when a longer validation is specifically needed; set it to 8 to test the exact canonical schedule.
- [x] Only after full 8-step sampling passes, move to reusable sampler/pipeline integration. Keep strict five-stage model residency and per-(step,block) progress/cancellation requirements.


## Local Flask Studio — diagnostic interface

- [x] Add a localhost-only Flask application with a separate templates/ HTML page, static/css/ stylesheet, and static/js/ client.
- [x] Expose prompt input and selectable 2–8-step diagnostic runs; keep the diagnostic's editable TEST_STEPS = 2 as the default when launched directly.
- [x] Stream block-step progress into the activity monitor, show elapsed time and final compact JSON summary, and provide process-tree cancellation.
- [x] Keep the interface explicit that this diagnostic currently verifies final video/audio latents only; it does not decode VAE outputs or export playable media.
- [x] Run the Flask interface locally and validate generation jobs from the browser.
- [x] Connect the Studio to the reusable generation pipeline after sampler and sequential VAE decode integration; the UI does not launch debugging scripts.


### 2026-12-14 — End-to-end video + audio diagnostic added

- [x] Add `debugging/test_real_input_conditioned_video_audio.py`: runs the established real conditioning and joint sampler, preserves only final CPU latents across transformer teardown, decodes video with the standalone Video VAE, closes it, decodes audio with the standalone Audio VAE, closes it, then muxes both streams into MP4.
- [x] Verify the MP4 contains both a video and an audio stream using FFmpeg probing.
- [x] Preflight FFmpeg before starting the expensive model run; use system FFmpeg or the `imageio-ffmpeg` fallback (`requirements-debug-media.txt`).
- [x] Run real-checkpoint end-to-end video+audio generation on the local GTX 1650; confirmed successful MP4 output.
- [x] Inspect generated playback and confirm the video and audio streams are present and play together.


## Video generation UI — clean Krea-inspired Studio

**Build this after the joined video+audio generation path produces a playable MP4. This is the user-facing generation UI, not another diagnostic frontend.**

- [x] Use the Krea-inspired visual hierarchy and dark workspace/panel treatment as the Studio design reference; implement independently without old-repository code or dependencies.
- [x] Build the standalone Flask UI for LTX-2.3 video generation and connect it to the reusable video pipeline that exports one MP4 containing both video and audio.
- [x] Keep the interface clean: **no logs, no log console, no diagnostic JSON, no per-block output, and no scrolling activity feed.** Internal debugging and memory diagnostics are not exposed in the UI.
- [x] Use a video-oriented preview for the generated MP4, with playback controls and a way to open/download the finished file.
- [x] Provide the prompt and width/height controls; do not show orientation choices or aspect-ratio presets.
- [x] Use square-corner controls consistent with the reference styling; avoid rounded/pill buttons.
- [x] Keep the layout focused on video creation and the resulting video, without image-only controls or Krea-specific settings.
- [x] Show minimal user-facing states and real progress without exposing diagnostic log output.
- [x] Keep the UI separate from the generation engine; it calls the reusable pipeline API and does not import or execute debugging scripts.
- [x] Preserve stage cleanup/cancellation behavior and keep intermediate latents in memory; no intermediate latent files are written.


## Production pipeline and Studio implementation

- [x] Extract the validated real-input paired video/audio generation path into `engine/`; production imports do not reference `debugging/`.
- [x] Add runtime geometry arguments for width, height, frames, FPS and positive sampler steps; width/height are validated against the model's 32-pixel geometry requirement.
- [x] Add Flask job management, structured stage/block progress, cancellation, MP4 playback and download routes.
- [x] Route beta Studio console progress logging through beta_app.py's progress callback; keep reusable T2V/I2V pipeline APIs free of unconditional progress-console output.
- [x] Replace the disabled UI shell with the clean Krea-inspired video Studio: prompt, width and height only; square-corner controls; no logs or diagnostic console.
- [x] Pull and run the Studio locally with configured model assets; verify UI-triggered generation produces playable video with audio.


## Runtime filename cleanup

- [x] Remove the `test_gguf_` prefix from filenames under `engine/runtime/` and update every import and file reference to match. Keep this as a filename-only cleanup; do not change runtime behavior.

## I2V — reference image preprocessing

- [x] User-confirmed standalone Video VAE reference-image encode → decode roundtrip works.
- [x] Identify the installed Scalerack package API: `import scalerack`; call `scalerack.magic_kernel_sharp(image, width=..., height=..., version=2021)`.
- [x] Add `debugging/test_i2v_resize_crop_encode.py`: RGB conversion → full-image Scalerack cover resize → center crop → standalone Video VAE encode. The script reports original/resized/cropped dimensions and checks latent shape, finiteness, and encoder CPU offload.
- [x] User-run `debugging/test_i2v_resize_crop_encode.py` passed on `start_frame.png`: Scalerack cover resize 512x293, center crop 512x288, latent `[1,128,1,9,16]`, finite values, encoder CPU offload.
- [x] Verify official LTX image replacement semantics: `VideoConditionByLatentIndex(latent_idx=0, strength=1.0)`, first-latent denoise mask 0, per-token timestep 0, clean-latent post-processing.
- [x] Add `debugging/test_i2v_conditioning_sampler.py` for isolated real Gemma context + real GGUF blocks + I2V sampler checks; no `app.py` or production changes.
- [x] Run and validate the standalone I2V conditioning/sampler path with the real reference image; preserve the existing T2V path.


## Reusable pipeline LoRA support

- [x] Reuse the prior validated adapter inventory and GGUF compatibility results: 1,056/1,056 adapter targets and shapes matched; no repeat local inspection required.
- [x] Integrate the validated A/B + per-module alpha mapping into the shared streamed GGUF projection path for video, audio, AV attention, and both FFNs.
- [x] Apply the LoRA delta inside the one-projection-at-a-time GGUF linear path; do not merge or stage the full transformer or adapter on GPU.
- [x] Expose optional adapter path and scale through both `T2VPipelineConfig` / `I2VPipelineConfig` and per-call overrides.
- [x] Route T2V and I2V through the same LoRA-aware block executor; preserve the no-LoRA projection path.
- [x] Add a CPU-only real-adapter/real-GGUF integration projection test. [ ] User-run test on Windows; [ ] full T2V/I2V CUDA generation with LoRA and no-LoRA comparison.
- [x] Wire the Studio LoRA checkbox/strength control to the reusable API; missing adapter is rejected before job start.


### 2026-12-15 — I2V sampling progress metadata parity

- Fixed `pipelines/runtime/i2v_core.py` to emit the same block-progress fields as the working T2V sampler: `completed_blocks`, `total_blocks`, and `last_block`, alongside block-step totals, memory statistics, and elapsed time.
- The beta Studio logger reads those three fields to display the current block and its position as `(n/48)`. Their absence in I2V caused the displayed `(?/?)` even though the sampler was reporting the step and completed block-step pairs correctly.
- Code pushed to `lite_sulphur2_video`: `7d51083d4821a5f2834cb8065d31afbce20f35ce`.
- Local Windows I2V run is pending; verify that the block position now displays `(1/48)` and increments through the run.


## LoRA stacking — first implementation

- [x] Add `LoRAStack` to `pipelines/runtime/lora.py`; preserve the existing `LoRAStore` single-adapter implementation.
- [x] Apply each adapter's delta sequentially to the same projection output, producing an additive stack without merging weights or keeping multiple adapters' factors on GPU.
- [x] Support one path or an ordered list of adapter paths, one shared strength or a per-adapter strength list, and reject duplicate paths / strength-count mismatches.
- [x] Route reusable T2V and I2V pipeline execution through `LoRAStack`; expose adapter count in result metadata.
- [x] Remove obsolete `temp_tests/test_transformer.py` and add `temp_tests/lora_stack_tests.py`.
- [x] User-run `python temp_tests\\lora_stack_tests.py` — PASS (2026-12-15): all 8 checks passed; two synthetic adapters, same-target additive deltas, different targets, per-adapter strengths, finite outputs, cleanup, single-adapter compatibility, duplicate rejection, and strength-count validation. CPU-only; no full transformer loaded.
- [ ] Test two real adapters together on a short T2V run and a short I2V run. Preserve existing single-adapter and no-LoRA behavior.
- [ ] Add multi-select adapter controls to Studio after the stack test passes.


## ComfyUI integration — first conditioning node
- [x] Add root package registration through nodes.py and expose Sulphur 2 Text Conditioning.
- [x] Provide a standard CONDITIONING output plus a STRING diagnostics output for Preview as Text.
- [x] Use ComfyUI model-folder selectors for Gemma (models/text_encoders), connector projection (models/clip), and the Sulphur 2 GGUF connector source (models/diffusion_models).
- [x] Run Gemma/llama.cpp conditioning in a spawned worker and return only CPU conditioning tensors, so the worker process (and its llama.cpp runtime) exits before downstream sampling.
- [x] Leave prompt/output caching to ComfyUI; include configured model-file size/mtime in IS_CHANGED so replaced assets invalidate cached conditioning.
- [ ] Local ComfyUI validation pending: confirm the connector dropdown discovers the projection in `models/clip`, run one prompt, connect diagnostics to Preview as Text, and inspect compact JSON. The underlying Sulphur 2 Gemma/projection/connector path has already passed in the standalone engine; ComfyUI integration itself remains unverified.


### ComfyUI startup import failure — fixed (2026-12-16)
- User reported ComfyUI failing to load the custom node because `management/settings.py` used `from . import local_settings`, which raised ImportError when the optional file was absent.
- Replaced the relative from-import with `importlib.import_module()` and retained a narrow ModuleNotFoundError guard: only absence of this exact optional module is ignored; missing dependencies inside local_settings still propagate.
- Focused isolated-package test: PASS for both absent and present local_settings modules.
- Code commit: `79b0838`.
- [ ] Pull the fix and restart ComfyUI; confirm the custom node registers. Then continue the real conditioning validation above.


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


## ComfyUI — Custom Sulphur 2 Sampler

- [x] Add exact display name Custom Sulphur 2 Sampler and register it with the text-conditioning node.
- [x] Accept upstream CONDITIONING, video LATENT, and audio LATENT dictionaries.
- [x] Reuse the paired-stream sampler with externally supplied conditioning; do not encode Gemma a second time.
- [x] Return separate video/audio latent dictionaries without loading either VAE or decoding media.
- [x] Preserve and apply the video latent noise_mask; bypassed LTXVImgToVideoInplace input is T2V, active image-conditioned input is I2V.
- [ ] Restart ComfyUI and confirm both custom nodes register without import errors.
- [ ] Run a small T2V graph using bypass=true and verify both latent outputs update and remain finite.
- [ ] Run a small I2V graph using bypass=false and verify the masked first-frame latent is preserved while later frames are sampled.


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


## Sampler seed range

- [x] Declare the full unsigned 64-bit seed range on the Custom Sulphur 2 Sampler input; use a representative long default seed. Local ComfyUI randomization behavior remains to be verified.


## Scalerack image resize-and-crop node

- [x] Add a standalone ComfyUI IMAGE node using Scalerack Magic Kernel Sharp.
- [x] Resize to cover the requested width/height while preserving aspect ratio, then center-crop to the exact requested dimensions.
- [x] Preserve image batches and RGB/RGBA channels; return the input tensor's device and dtype.
- [ ] Verify node registration and a real image through the user's local ComfyUI instance.
- Install dependency from the custom-node folder with `python -m pip install -r requirements.txt` if ComfyUI Manager has not installed it.


### Sampler console progress and ETA

- [x] Mirror every completed transformer block-step pair to ComfyUI's console as compact JSON.
- [x] Include completed/total pairs, percentage, current step, last block, elapsed time, and ETA.
- [ ] Verify console output and ETA behavior during a local ComfyUI sampler run.


### 2026-12-16 — Sampler progress uses ComfyUI logging

- Replaced the direct `sys.__stdout__` write with `logging.getLogger(__name__).info(...)` in `conditioning/sampler_node.py`.
- Progress JSON records now go through Python's configured logging handlers and propagate to ComfyUI's root logging configuration, instead of bypassing it to the launching terminal (such as PyCharm).
- This is a source-level change. Verify on the next local run that records appear in the ComfyUI console; no local runtime is available in this editing session.

### ComfyUI I2V sampling parity

- [x] Keep upstream ComfyUI mask semantics: zero preserves the reference latent; one allows denoising.
- [x] Use Sulphur 2's native shifted LTX sigma schedule for masked I2V (`max_shift=4`, `base_shift=1.5`, terminal `0.1`).
- [x] Retain deterministic Euler for the positive-only conditioning interface; do not invoke CFG++ without a real unconditional conditioning pass.
- [x] User-run Windows I2V generation: user confirmed perfect subject identity and frame quality.


## 2026-12-16 — ComfyUI T2V/I2V acceptance

- [x] User-run ComfyUI I2V generation: perfect output.
- [x] User-run ComfyUI I2V with reference audio: passed.
- [x] User-run ComfyUI T2V regression after the I2V fix: perfect output.
- [x] Accept the current ComfyUI shared-pipeline implementation for both T2V and masked I2V.

No further I2V architecture change is needed. Keep I2V on the current masked path in `t2v_pipeline.py`; consider routing it to standalone `i2v_core.py` only if a future failure warrants it. Do not modify the standalone reference branch.


### One-time ComfyUI working-set trim before sampling

- [x] Run Python garbage collection once when the sampler node starts, after upstream conditioning has completed.
- [x] On Windows, call `psapi.EmptyWorkingSet` once before sampler setup and transformer block execution.
- [x] Keep the existing every-7-block working-set trims unchanged.
- [x] Make trimming best-effort so an API failure never prevents generation; report the result in sampler diagnostics.
- [ ] User-run Windows test: compare process/system RAM immediately before sampler start and during initial block execution; confirm T2V and I2V remain unchanged.
- Note: this trims reclaimable process working-set pages; it does not unload ComfyUI-managed VAEs or guarantee that their backing memory is freed. It may cause later page-ins if those CPU-resident models are reused.


## Standalone I2V parity tests — 2026-12-16

- [ ] Run `python temp_tests\\test_i2v_preprocess_parity.py "D:\\path\\to\\reference.png"` from the repository root.
- [ ] Confirm standalone PIL preprocessing matches the ComfyUI Scalerack IMAGE-node path at the default 544×256 target (maximum absolute pixel difference ≤ 1/255).
- [ ] If parity passes, add focused tests for `LTXVImgToVideoInplace` video-latent construction and `LTXVEmptyLatentAudio` audio-latent construction.
- Scope: no reference WAV, audio mask, sampler, model loading, CUDA, or latent disk writes in this first test.


## Standalone Sulphur 2 — no-reference I2V parity

- [x] Image preprocessing parity passed at 544×256; max absolute difference 0.00196087 (tolerance 0.00392257).
- [x] Video latent insertion/noise-mask parity passed exactly; video `[1,128,13,8,17]`, mask `[1,1,13,1,1]`.
- [ ] Validate `LTXVEmptyLatentAudio` construction.
- [ ] Validate combined no-reference I2V input preparation without invoking the sampler.
- [ ] Reference-audio encoding/mask/switch remains Phase 2, after no-reference I2V validation.

- [x] Fix empty-audio parity test's import failure: geometry helper now uses an absolute `management.settings` import, compatible with direct script execution after repo-root path setup. Awaiting rerun.


## Standalone no-reference I2V parity — update (2026-12-16)

- [x] Image preprocessing parity (Scalerack resize/crop).
- [x] Video latent insertion and noise-mask parity.
- [x] Empty audio latent geometry and zero initialization: `[1,8,101,16]` for 97 frames at 24 FPS.
- [ ] Add combined no-reference I2V input-contract validation; do not invoke the sampler yet.
- [ ] Validate full no-reference I2V generation after the input contract passes.
- [ ] Implement reference WAV/audio-mask path only after no-reference I2V is working (Phase 2).

Settings audit: `management/settings.py:LTX_GGUF` already resolves to `models/diffusion_models/sulphur-2-distilled-Q4_K_M.gguf`; no correction required.


- [ ] Run `python temp_tests\\test_i2v_no_ref_input_contract.py "D:\\path\\to\\the\\same\\reference-image.png"` and record its combined result.


## Scope correction — no start image in current path
- [ ] Run `python temp_tests\\test_i2v_no_ref_input_contract.py` (no image argument).
- [ ] Validate the no-start-frame video/audio latent inputs, then the sampler path.
- [ ] Defer `test_i2v_preprocess_parity.py` and `test_i2v_video_latent_parity.py` until start-frame I2V work.
- [ ] Defer reference WAV/audio-mask support until after no-reference audio works.


- [x] Previous image-conditioned combined test passed (image preprocessing + synthetic video latent/mask parity + empty audio latent); retain as deferred start-frame evidence only.
- [ ] Pull corrected no-start-frame test commit 7fe7e6233e3288d8430191c0fedb5734ebd854e3 and run python temp_tests\test_i2v_no_ref_input_contract.py with no image argument.


- [x] Corrected no-start-frame/no-reference-audio empty AV latent contract test passed: video [1,128,13,8,17] and audio [1,8,101,16], both float32 and zero-filled; 97 frames at 24 FPS. No image, reference audio, sampler, ComfyUI, CUDA, VAE weights, or file writes.
- [ ] Trace the standalone T2V pipeline's actual video/audio latent creation and sampler handoff; add a no-start-frame test for the real runtime path (not just synthetic zero tensors) before attempting full generation.


- [ ] Add a lightweight, no-model-load test for the actual no-start T2V initialization contract: geometry-derived video/audio shapes, seeded random noise creation, and all-ones video mask. Keep it separate from the zero-filled geometry contract test. Then validate sampler handoff without loading ComfyUI.


### No-start T2V runtime noise initialization
- [x] Extract actual runtime initialization into `pipelines/runtime/t2v_latent_init.py` and call it from `pipelines/t2v_pipeline.py` without changing RNG order or mask semantics.
- [ ] Run `python temp_tests\\test_no_start_t2v_noise_init.py`.
- [ ] After this passes, validate the latent-to-token projection and first sampler-step handoff without loading ComfyUI or the full model.


- [x] `test_no_start_t2v_noise_init.py` passed: video `[1,128,13,8,17]`, audio `[1,8,101,16]`, full all-ones mask `[1,1,13,8,17]`, finite/nonzero seeded noise and deterministic repeatability. CPU-only; no ComfyUI, CUDA, model loads, or writes.
- [ ] Validate real runtime latent-to-token reshaping and patchify projection inputs/outputs using actual projection weights or a small deterministic projection fixture, without loading the full transformer or invoking ComfyUI.
- [ ] Then test the first denoising-step input handoff boundary.


- [ ] Run `python temp_tests\\test_no_start_t2v_real_projection.py` (requires the configured Sulphur GGUF and CUDA).
- [ ] If it passes, validate the first transformer-block input boundary and sampler handoff, without executing all blocks.


- [x] Fix `transformer_input_projection.py` package-relative imports for direct standalone test execution; use absolute repository-root imports.
- [ ] Rerun `python temp_tests\\test_no_start_t2v_real_projection.py`.


### No-start T2V projection — PASS (2026-12-16)
- [x] Run `temp_tests/test_no_start_t2v_real_projection.py` on the GTX 1650.
- [x] Verify production latent reshape and real Sulphur GGUF video/audio patchify projections.
- [x] Confirm video [1,1768,128] → [1,1768,4096] and audio [1,101,128] → [1,101,2048], finite FP16 outputs; peak CUDA 61,575,680 bytes.
- [x] Confirm no transformer blocks, sampler, ComfyUI imports, or file writes.
- [ ] Validate exact first transformer-block input preparation/handoff with real projected AV hidden states and conditioning inputs; do not execute the full 48-block stack.
- [ ] After the first-block boundary passes, execute one real transformer block only, with strict VRAM cleanup/finite checks, before attempting multi-block denoising.


- [ ] Run `python temp_tests\\test_no_start_t2v_first_block_input_boundary.py` on the GTX 1650.
- [ ] Confirm first-block input shapes/finite values with real GGUF patchify, AdaLN, block-0 tables, and production RoPE. Conditioning contexts are synthetic shape-valid fixtures; Gemma is not part of this test.
- [ ] After boundary pass, execute one real block only; do not run the full 48-block stack.


- [x] Fix root-level management imports in `adaln_timestep.py` and `t2v_pipeline.py` so standalone root-launched test scripts resolve imports consistently.


- [x] Run first-block input boundary test: real GGUF patchify/AdaLN, six block-0 modulation tables, production RoPE; finite first-block AV inputs and expected shapes. GTX 1650 peak CUDA 589,608,448 bytes. Conditioning contexts were synthetic.
- [ ] Execute exactly one real paired video/audio transformer block (block 0) using real block-0 GGUF weights and synthetic shape-valid conditioning contexts. Check finite outputs and VRAM; no sampler or full 48-block run.


- [ ] Run the updated `test_no_start_t2v_first_block_input_boundary.py`; it now executes exactly one real paired AV transformer block (block 0), using synthetic shape-valid contexts. Check finite outputs, output shapes, peak CUDA memory, and safety guard. No sampler or other blocks.


### No-start T2V real transformer execution
- [x] Execute exactly one real paired AV transformer block (block 0) using real GGUF weights; verify video/audio output shapes and finite values.
- [x] GTX 1650 result: video [1,1768,4096], audio [1,101,2048], finite; peak CUDA 543,213,056 bytes; maximum staged matrix 134,217,728 bytes.
- [x] Confirm only one block executed; no sampler, ComfyUI imports, or file writes. Conditioning contexts are synthetic shape-valid fixtures, not Gemma output.
- [ ] Validate two sequential real paired blocks (0 then 1), passing block-0 AV outputs into block 1; no sampler or full-stack execution.


- [ ] Run `python temp_tests\\test_no_start_t2v_two_real_paired_blocks.py` on GTX 1650.
- [ ] Verify blocks 0 and 1 execute sequentially with block-0 AV outputs passed into block 1; real GGUF weights; finite outputs after each block; 1 GiB free-VRAM reserve.
- [ ] Keep conditioning contexts explicitly synthetic; no sampler, full 48-block stack, ComfyUI, or file writes.


### Sequential real paired transformer blocks
- [x] Execute blocks 0 and 1 sequentially with real GGUF weights; pass AV outputs from block 0 into block 1.
- [x] GTX 1650 result: finite video [1,1768,4096] and audio [1,101,2048]; peak CUDA 558,110,208 bytes; 128 MiB maximum staged matrix per block.
- [x] Confirm synthetic conditioning context, no sampler, no ComfyUI imports, and no file writes.
- [ ] Run four sequential real paired blocks (0–3), validating finite outputs after each block with the 1 GiB free-VRAM reserve.


- [ ] Run `python temp_tests\\test_no_start_t2v_four_real_paired_blocks.py` on GTX 1650; validate sequential blocks 0–3 and finite outputs after each block. Keep 1 GiB free-VRAM reserve; no sampler/full stack.


## 2026-12-16 — No-start T2V sequential blocks

- [x] Four real paired transformer blocks (0–3) execute sequentially with finite AV outputs; peak CUDA allocation 558,110,208 bytes; maximum staged matrix 128 MiB per block. Contexts are synthetic shape-valid fixtures, not Gemma conditioning; sampler not invoked.
- [ ] Preserve and verify Windows `trim_working_set` after every 7 transformer blocks. This is distinct from CUDA cache cleanup and must not be removed. Next test: blocks 0–7, confirming trim invocation after block 7 and finite output afterward.


- [ ] Run `temp_tests/test_no_start_t2v_eight_real_paired_blocks.py`: sequential blocks 0–7, verify the Windows `trim_working_set()` call occurs after block 7 and all AV outputs remain finite. Test commit: `2c80610b719db0c86cb409da72e445d469d43a03`.


## 2026-12-16 — Eight-block T2V PASS and live-progress requirement

- [x] Blocks 0–7 execute sequentially with finite AV outputs; Windows working-set trim confirmed after block 7; peak CUDA allocation 558,110,208 bytes; max staged matrix 128 MiB/block.
- [x] Require visible, flushed console progress for every long-running test: stage markers, block X/N, completion, and trim events.
- [x] Added progress to the eight-block test (`7d93d44caa3706411ad5b05cdc8655c5f4f3c1c4`).
- [ ] Run `temp_tests/test_no_start_t2v_sixteen_real_paired_blocks.py` (`371007e0b303491a243b5a30207b6b2e67a9abd6`); verify finite outputs and working-set trims after blocks 7 and 14. Keep synthetic contexts and no sampler/full stack.


## 2026-12-16 — Sixteen-block PASS; full-stack validation and reusable trim setting

- [x] Execute all 16 paired AV transformer blocks sequentially using real GGUF weights; finite video/audio outputs after the full run.
- [x] Confirm Windows working-set trims after blocks 7 and 14; peak CUDA allocation 558,110,208 bytes; max staged matrix 128 MiB/block.
- [x] Keep conditioning status explicit: synthetic shape-valid contexts, not Gemma conditioning. No sampler, ComfyUI imports, or file writes.
- [ ] Run `python temp_tests\\test_no_start_t2v_forty_eight_real_paired_blocks.py` and verify all 48 blocks, finite outputs, and trim events after completed blocks 7, 14, 21, 28, 35, and 42. Test commit: `4e8775e4415e4dedef5cb76e589e389f41ea6401`.
- [ ] After 48-block pass, integrate the same trim policy into the callable `T2VPipeline`: expose `working_set_trim_interval` through `T2VPipelineConfig` and a per-call override, default 7, validate it, report effective cadence/events, and retain flushed progress callbacks. Do not conflate working-set trim with CUDA cache cleanup.
- [ ] Next, replace synthetic conditioning with actual Gemma conditioning and validate the full sampler path; only then proceed to VAE decode/output.


## 2026-12-16 — Full 48-block PASS; configurable reusable trim API

- [x] Execute all 48 paired AV transformer blocks sequentially with real GGUF weights; finite video/audio outputs after all blocks.
- [x] Confirm working-set trims after blocks 7, 14, 21, 28, 35, and 42; peak CUDA allocation 558,110,208 bytes; max staged matrix 128 MiB/block.
- [x] Keep conditioning status explicit: synthetic shape-valid contexts, not Gemma output. No sampler, ComfyUI imports, or file writes.
- [x] Add `T2VPipelineConfig.working_set_trim_interval` (default 7) and per-call `T2VPipeline(...)(..., working_set_trim_interval=N)` override. Validate positive integer; reject 0, negative, bool, float, and string values.
- [x] Emit flushed `working_set_trim` progress events and return trim cadence/event metadata. Preserve Windows OS working-set trim separately from `torch.cuda.empty_cache()`.
- [ ] Run CPU-only API contract test: `python temp_tests\\test_t2v_working_set_trim_api.py` (commit `e3e5ecb934e860bc9e71921d7f36366834cd1cd6`).
- [ ] After API test passes, integrate real Gemma conditioning into the full 48-block path and validate sampler behavior; only then proceed to VAE decode/output.


## 2026-12-16 — Reusable trim API test PASS

- [x] CPU-only `t2v_working_set_trim_api`: default 7, config override 3, constructor override 5, and 10 invalid values rejected.
- [x] Confirms trim API configuration and validation. Runtime trim cadence remains covered by the 48-block test.
- [ ] Next: standalone real Gemma conditioning test, then real Gemma context through 48 paired blocks and sampler. Keep this phase no-start/no-reference-audio.


## 2026-12-16 — Real Gemma conditioning validation

- [x] Reusable working-set trim API contract test passed: default 7, config override 3, constructor override 5, 10 invalid values rejected.
- [x] Add explicit prompt-cache bypass (`use_cache=False`) for tests that must prove real Gemma execution.
- [ ] Run `python temp_tests\\test_no_start_t2v_real_gemma_conditioning.py` to validate isolated real Gemma+connector output and CPU context boundary without cache.
- [ ] Feed real Gemma contexts into one real paired transformer block; then all 48 blocks and sampler. Keep no-start/no-reference-audio scope.


- [x] Validate no-start T2V real Gemma GGUF + connector conditioning with cache bypassed: combined context `[1,1024,6144]` float32, split video/audio contexts `[1,1024,4096]` / `[1,1024,2048]`, valid `[1,1024]` mask, finite output, clean CUDA child-process exit, no parent `llama_cpp`, no transformer/sampler/files.
- [ ] Integrate real Gemma conditioning into the sequential 48-block paired transformer execution; retain live progress and 7-block working-set trim cadence.


- [ ] Run `python temp_tests\\test_no_start_t2v_real_gemma_full_sampler.py`: pipeline-owned real Gemma conditioning, all 48 paired transformer blocks, one denoising step, finite updated video/audio latents, and working-set trims every 7 blocks. Keep no-start/no-reference-audio scope; VAE decode and file writes disabled.


- [x] Run `no_start_t2v_real_gemma_full_sampler`: real pipeline-owned Gemma GGUF + connector context `[1,1024,6144]`; isolated worker exited before transformer and no `llama_cpp` leakage.
- [x] Execute all 48 real paired transformer blocks for one sampler step (48 block-step pairs); both video/audio latents updated and finite.
- [x] Final latents finite: video `[1,128,13,8,17]`, audio `[1,8,101,16]`; peak CUDA 542,465,536 bytes; elapsed 317.245 seconds.
- [x] Working-set trim every 7 blocks, all invoked after 7, 14, 21, 28, 35, 42. No VAE decode or file writes.
- [ ] Validate VAE decode/output from the real sampled video/audio latents; keep no-start/no-reference-audio scope and preserve live progress/memory cleanup.


- [ ] Run `python temp_tests\\test_no_start_t2v_real_gemma_vae_decode.py`: real Gemma conditioning + 48 paired blocks + one sampler step + video/audio VAE decode. Validate finite decoded outputs and expected video/audio shapes. Do not write media or latent files.


- [x] Validate complete no-start T2V path with real Gemma conditioning, all 48 paired transformer blocks, one sampler step, and standalone video/audio VAE decode. PASS (2026-12-16): video `[1,97,256,544,3]`, audio `[1,2,192480]` at 48 kHz; both finite; peak CUDA 542,465,536 bytes; 291.051 s; no media/latent files written. Output encoding/muxing remains separate.


- [ ] Run `python temp_tests\\test_no_start_t2v_real_gemma_mux.py`: repeat the validated real Gemma + 48-block + one-step no-start T2V path, decode both standalone VAEs, encode H.264 video, mux AAC audio into `outputs/no_start_t2v_mux_test.mp4`, and verify both streams can be decoded by FFmpeg. Expected metadata: 97 frames at 544×256 / 24 FPS; stereo 48 kHz audio, 192,480 samples. No latent/intermediate files.


- [x] Validate complete no-start T2V MP4 export. PASS (2026-12-16): real Gemma + 48 blocks + 1 sampler step + both standalone VAEs; H.264 video 97 frames at 544×256 / 24 FPS; AAC stereo 48 kHz, 192,480 samples; final MP4 2,580,835 bytes; FFmpeg decoded both streams; peak CUDA 542,465,536 bytes; 285.69 s; no latent files written. Next: prepare the separate I2V test using the user's source image path and prompt.


## 2026-12-16 — Real-image I2V integration test prepared

- [ ] Run `python temp_tests\\test_i2v_real_gemma_mux.py` using `C:\\Users\\User\\PycharmProjects\\WAN_VIDEO\\frames\\Testing\\start_frame.png` and the user-supplied dialogue/giggle prompt.
- Test settings: 544×256, 97 frames at 24 FPS, 4 sampler steps; no reference audio; pipeline-owned real Gemma + connector; 48 paired AV blocks; standalone video/audio VAE decode; production MP4 mux to `outputs/i2v_start_frame_test.mp4`.
- Validate image encode geometry, exact first-latent pinning after every sampler step, both MP4 streams and FFmpeg decode, and no latent-file writes. Test commit `e3988bda50304b49ebe37be5c476c3be1cac7f5e`.


## 2026-12-16 — I2V standalone import correction

- [x] Fixed root-launched import failure in `pipelines/i2v_pipeline.py`: `..management.settings` → `management.settings`.
- Fix commit: `d575ed71316c79e4e07201d455c5f37025291d9e`.
- [ ] Rerun `python temp_tests\\test_i2v_real_gemma_mux.py`; the I2V integration test remains unvalidated beyond import.


## 2026-12-16 — I2V working-set trim API

- [x] Add configurable working_set_trim_interval (default 7) to I2V config, constructor, and per-call API; validate positive integers.
- [x] Apply cadence across completed transformer block executions and sampler steps; emit flushed trim progress events and result metadata; retain Windows failure checks.
- [ ] Run python temp_tests\test_i2v_working_set_trim_api.py (CPU-only contract test).
- [ ] Rerun python temp_tests\test_i2v_real_gemma_mux.py to validate real I2V execution with default trim cadence.


## 2026-12-16 — TIA2V reference-audio pipeline

- [x] Add separate `pipelines/tia2v_pipeline.py` public API and `pipelines/runtime/tia2v_core.py`; leave existing T2V/I2V files unchanged.
- [x] Support text + reference WAV and optional image.
- [x] Make reference WAV duration determine default legal causal video frame geometry; no fixed 97-frame assumption.
- [x] Encode reference WAV with standalone Audio VAE; preserve fixed-noise reference latent across every sampler step with zero audio timestep/mask semantics; verify final latent is exact.
- [x] Mux original reference WAV into final MP4; model audio prediction is not used as output audio.
- [x] Add configurable working-set trim interval (default 7) and flushed progress events.
- [x] Add CPU-only API contract test: `python temp_tests\\test_tia2v_pipeline_contract.py`.
- [ ] Run CPU-only API contract test and report compact JSON.
- [ ] Run first full TIA2V test with the previously used 3.12-second `output.wav`, prompt `The woman speaks with basic hand gestures.`, optional `start_frame.png`, 544×256, 24 FPS, and 2 inference steps (matching the already-passed audio-reference test). Verify 48 blocks, trim events, exact audio latent restoration, original WAV mux, and both MP4 streams. Do not overwrite the user's local I2V test step setting.

- [x] Add full real-Gemma integration harness `temp_tests/test_tia2v_real_gemma_mux.py` using the known reference image/audio and previously passed 2-step audio-reference setting.
- [ ] After CPU contract PASS, run `python temp_tests\\test_tia2v_real_gemma_mux.py` and return its compact JSON result.

- [x] Fix first TIA2V contract-test import failure: correct indentation around optional-image first-latent pinning in `pipelines/runtime/tia2v_core.py` (commit `53187127fd6de73608783352e2a1e5fa8bd8e366`).
- [ ] Rerun `python temp_tests\\test_tia2v_pipeline_contract.py`; report result before starting the full model test.

- [x] CPU API contract test PASS: `python temp_tests\\test_tia2v_pipeline_contract.py` — default trim 7; config override 3; constructor override 5; 12 invalid trim values rejected; optional image API; 3.12s audio at 24fps derives 73 frames; no CUDA required.
- [x] Full real-Gemma reference-audio MP4 test PASS: `python temp_tests\\test_tia2v_real_gemma_mux.py` — image-conditioned; 3.12s source WAV; 73 frames at 544×256 / 24 FPS; 2 steps; 48 blocks / 96 block-step pairs; 13 working-set trims; exact reference audio latent; original WAV mux; FFmpeg decoded both streams; 286,120-byte MP4; no latent file; 582.73 s.


### 2026-12-16 — Full real-Gemma TIA2V reference-audio + image MP4 integration — PASS

User-reported result: `tia2v_real_gemma_reference_audio_mux`, status `ok`.

- Image-conditioned TIA2V completed with the 3.12-second reference WAV; duration-derived video output: 73 frames, 544×256 at 24 FPS (3.0417 s), 2 sampler steps.
- All 48 transformer blocks executed for each step: 96 block-step pairs. Working-set trim events: 13, matching the configured 7-block cadence across the complete run.
- Reference audio latent remained bit-exact; final mux used the original WAV; FFmpeg decoded both MP4 streams.
- Output: `C:\\Users\\User\\Desktop\\tests\\lite_video\\temp_tests\\outputs\\tia2v_reference_audio_test.mp4` (286,120 bytes).
- No latent file written. Elapsed: 582.73 s.

This validates the full image-conditioned TIA2V path: real Gemma conditioning, 48-block AV sampling, fixed reference-audio preservation, standalone VAE/media output, original-WAV mux, and successful decode. The earlier CPU API contract test also passed. TIA2V is now end-to-end validated for this reference-audio case.
\n\n### Experimental T2V early-step block skipping (pending local run)\n\n- [x] Add isolated test harness `temp_tests/test_t2v_early_step_block_skip.py` on `standalone_sulphur2-dev`.\n- [ ] Run `python temp_tests\\\\test_t2v_early_step_block_skip.py` and return its compact JSON result.\n- Experiment B: 3 steps; execute 40/48 blocks in steps 1 and 2, then all 48 in step 3. Eight evenly spaced zero-based block indices are bypassed in the first two steps only.\n- The test temporarily wraps `pipelines.t2v_pipeline.execute_block`; bypassed blocks pass hidden states through unchanged. It restores the original function in `finally`; production pipeline source is not modified.\n- Output target: `outputs/t2v_early_step_block_skip_b.mp4`.\n