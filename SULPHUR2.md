<!-- STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE. -->

# Sulphur 2 Investigation Log

Branch: `lite_sulphur2_video`  
Repository: `ziyaad30/lite_video`

This file is the persistent record of Sulphur 2 inspection results and next steps. Update it as tests are completed so results and commands do not need to be repeated.

## Target model

- Local GGUF: `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf`
- File size: 14,192,868,768 bytes (~14.19 GB)
- GGUF architecture metadata: `ltxv`
- `general.name`: null
- `general.file_type`: 15
- Quantization version: 2
- Tensor count: 4,444

## Descriptor inspection

Verified by running `temp_tests/test_transformer.py` against the Sulphur GGUF. The script read descriptors only; it did not read tensor payloads, use CUDA, or write files.

| GGUF type | Tensor count |
|---|---:|
| F32 | 2,670 |
| Q4_K | 1,376 |
| Q6_K | 368 |
| BF16 | 30 |
| Q5_K | 0 |
| **Total** | **4,444** |

For comparison, the initial accidentally inspected LTX-2.3 file had 4,444 tensors but a different type distribution (F32 2,700; Q4_K 1,242; Q5_K 68; Q6_K 322; BF16 112). That was caused by the local settings override pointing to LTX-2.3; it is not a Sulphur result.

## Main transformer block 0

Command:
```bat
python temp_tests\\test_transformer.py --tensor transformer_blocks.0 --limit 130
```

Result: 86 matching tensors, all shown.

Observed structure and dimensions:

- Main video stream width: 4,096.
- Audio stream width: 2,048.
- Video self-attention modules: `attn1`, `attn2`.
- Audio self-attention modules: `audio_attn1`, `audio_attn2`.
- Bidirectional cross-attention: `audio_to_video_attn`, `video_to_audio_attn`.
- Separate video FFN: `ff.net.0.proj` and `ff.net.2`; intermediate width 16,384.
- Separate audio FFN: `audio_ff.net.0.proj` and `audio_ff.net.2`; intermediate width 8,192.
- Video conditioning tables: `prompt_scale_shift_table` shape [4096, 2], `scale_shift_table` shape [4096, 9].
- Audio conditioning tables: `audio_prompt_scale_shift_table` shape [2048, 2], `audio_scale_shift_table` shape [2048, 9].
- Cross-attention conditioning tables: `scale_shift_table_a2v_ca_audio` shape [2048, 5], `scale_shift_table_a2v_ca_video` shape [4096, 5].
- Projection weights include Q4_K and Q6_K. Biases and normalization tensors are generally F32.

Selected exact tensor shapes observed:

| Tensor | Shape | GGUF type |
|---|---:|---|
| `attn1.to_q.weight` | [4096, 4096] | Q4_K |
| `attn1.to_v.weight` | [4096, 4096] | Q6_K |
| `audio_attn1.to_q.weight` | [2048, 2048] | Q4_K |
| `audio_attn1.to_v.weight` | [2048, 2048] | Q6_K |
| `audio_to_video_attn.to_q.weight` | [4096, 2048] | Q4_K |
| `audio_to_video_attn.to_out.0.weight` | [2048, 4096] | Q4_K |
| `video_to_audio_attn.to_q.weight` | [2048, 2048] | Q4_K |
| `video_to_audio_attn.to_k.weight` | [4096, 2048] | Q4_K |
| `ff.net.0.proj.weight` | [4096, 16384] | Q4_K |
| `ff.net.2.weight` | [16384, 4096] | Q6_K |
| `audio_ff.net.0.proj.weight` | [2048, 8192] | Q4_K |
| `audio_ff.net.2.weight` | [8192, 2048] | Q4_K |

The full 86-tensor output is in the conversation history. Re-run the command only if the underlying model or inspection code changes; do not ask for it again just to recover these facts.

## Additional adaptive conditioning module

Command:
```bat
python temp_tests\\test_transformer.py --tensor av_ca_video_scale_shift_adaln_single
```

Result: 6 tensors.

| Tensor | Shape | GGUF type |
|---|---:|---|
| `emb.timestep_embedder.linear_1.bias` | [4096] | F32 |
| `emb.timestep_embedder.linear_1.weight` | [256, 4096] | BF16 |
| `emb.timestep_embedder.linear_2.bias` | [4096] | F32 |
| `emb.timestep_embedder.linear_2.weight` | [4096, 4096] | BF16 |
| `linear.bias` | [16384] | F32 |
| `linear.weight` | [4096, 16384] | BF16 |

This is a distinct additional adaptive scale/shift conditioning path. Its execution semantics and mapping into the model implementation have not yet been verified.

## Important constraints

- Do not assume that matching `general.architecture=ltxv` or matching tensor count proves implementation compatibility with the existing LTX-2.3 pipeline.
- Do not modify the production transformer implementation until the tensor mapping and required forward operations are understood.
- Descriptor inspection is not payload loading, dequantization, CUDA execution, or a generation test.
- Preserve the existing low-VRAM approach: one transformer block staged at a time, bounded working set, cleanup between blocks, finite checks, progress, cancellation, and memory guards.
- Keep Sulphur 2 work isolated on `lite_sulphur2_video`.

## Current investigation status

- [x] Correct Sulphur GGUF path confirmed.
- [x] GGUF metadata and per-type tensor counts recorded.
- [x] Main transformer block 0 descriptor structure recorded (86 tensors).
- [x] Additional `av_ca_video_scale_shift_adaln_single` module recorded (6 tensors).
- [ ] Inspect top-level `adaln_single` tensors.
- [ ] Inspect all transformer block indices and confirm block count / uniformity.
- [ ] Inspect remaining top-level video/audio modules and embeddings.
- [ ] Compare Sulphur tensor names and shapes against the existing implementation.
- [ ] Build a read-only tensor mapping/compatibility audit.
- [ ] Only after audit, design isolated real-payload loading and block execution tests.
- [ ] Test on the user's local GTX 1650 4 GB system; no such test has been run yet.

## Next command

The next not-yet-recorded inspection requested is:

```bat
python temp_tests\\test_transformer.py --tensor adaln_single
```

Proceed one command at a time: provide exactly one command, wait for its output, record the result here, then provide the next command.


## Top-level adaptive normalization modules

Command:
```bat
python temp_tests\\test_transformer.py --tensor adaln_single
```

Result: 48 matching tensors; the inspector displayed the first 24 because its default display limit is 24. The output confirms multiple distinct adaptive-normalization families, not just the standard video/audio pair.

Observed in the displayed 24:

| Module | Timestep embedder dimensions | Output linear dimensions |
|---|---|---|
| `adaln_single` | 256 -> 4096 -> 4096 | [4096, 36864] |
| `audio_adaln_single` | 256 -> 2048 -> 2048 | [2048, 18432] |
| `audio_prompt_adaln_single` | 256 -> 2048 -> 2048 | [2048, 4096] |
| `av_ca_a2v_gate_adaln_single` | 256 -> 4096 -> 4096 | [4096, 4096] |

For these displayed modules, linear weights are BF16 and biases are F32. The full filter matched 48 tensors, but only 24 were shown; the remaining 24 names/shapes/types have not yet been recorded. No payloads were read and no CUDA was used.

## Updated investigation status

- [x] Inspect top-level `adaln_single` family (48 matches; 24 displayed).
- [ ] Inspect all 48 matching tensors with `--all` or a sufficient limit to record the remaining module families.


### Complete adaptive-normalization inventory (48 tensors)

Command:
```bat
python temp_tests\\test_transformer.py --tensor adaln_single --all
```

Result: all 48 matching tensors displayed. Eight module families, six tensors each:

| Module family | Embedder width | Output projection shape |
|---|---:|---:|
| `adaln_single` | 4096 | [4096, 36864] |
| `audio_adaln_single` | 2048 | [2048, 18432] |
| `audio_prompt_adaln_single` | 2048 | [2048, 4096] |
| `av_ca_a2v_gate_adaln_single` | 4096 | [4096, 4096] |
| `av_ca_audio_scale_shift_adaln_single` | 2048 | [2048, 8192] |
| `av_ca_v2a_gate_adaln_single` | 2048 | [2048, 2048] |
| `av_ca_video_scale_shift_adaln_single` | 4096 | [4096, 16384] |
| `prompt_adaln_single` | 4096 | [4096, 8192] |

Each family has timestep embedder layers with input width 256 and hidden/output width matching its embedder width. Linear weights are BF16; biases are F32. Output projection shapes above are GGUF descriptor shapes [input, output] as reported by the inspector.

This completes the top-level adaptive-normalization inventory. No tensor payloads were read; no CUDA execution or files written by the inspection.

### Updated status

- [x] Inspect all 48 top-level adaptive-normalization tensors; eight module families recorded.


### Transformer-block tensor inventory scan

Command:
```bat
python temp_tests\\test_transformer.py --tensor transformer_blocks.
```

Result:
- 4,128 tensors match the `transformer_blocks.` prefix.
- Default display limit showed the first 24 tensors from block 0, including both `attn1` and `attn2` Q/K/V/output projections, Q/K normalization, and gate-logit projections.
- The full descriptor still contains 4,444 tensors.
- This prefix count alone does **not** establish the number of blocks; the inspector needs to report the distinct block indices (or the maximum index) without dumping thousands of tensor records.
- Inspection remained descriptor-only: no payload reads, CUDA, or file writes.


### Diagnostic helper enhancement

Added `--block-summary` to `temp_tests/test_transformer.py` (commits `ea20b60` and regex correction `f72fa48`). It reports distinct block indices and per-block tensor counts without printing thousands of descriptors. This is a descriptor-only scan and does not read tensor payloads or use CUDA.


### Transformer block inventory — confirmed

Command:
```bat
python temp_tests\\test_transformer.py --block-summary
```

Result:
- Exactly 48 transformer blocks, indexed 0 through 47.
- Every block has exactly 86 tensors.
- Total block tensors: 48 × 86 = 4,128, matching the prefix-filter count.
- Full GGUF tensor count: 4,444; therefore 316 tensors are outside the `transformer_blocks.N.` namespace.
- Descriptor-only inspection; no payload reads, CUDA, or file writes.

This confirms the Sulphur 2 GGUF has a 48-block transformer stack. It does not by itself establish compatibility with the current runtime implementation.


### Runtime compatibility audit — first confirmed blocker

Reviewed the current T2V runtime wiring and `engine/runtime/adaln_timestep.py`.

- The T2V sampler already names all eight discovered AdaLN families in its per-step `specs` mapping, including both AV gate paths and both AV scale/shift paths.
- However, the current AdaLN tensor staging helper `tensor_cpu()` explicitly rejects every GGUF tensor type except F32 (`expected_f32:<tensor>`).
- The Sulphur descriptor inventory shows all AdaLN linear weights are BF16 and their biases are F32. Therefore, the current AdaLN staging path is incompatible with Sulphur's BF16 AdaLN weights as written. This is a code/descriptor mismatch, not yet a runtime test result.
- `shape_of()` reverses GGUF descriptor dimensions before comparing PyTorch linear shapes; retain that convention when adapting the BF16 path.
- Next validation: run the existing AdaLN test against the corrected Sulphur model path to capture the exact first failure before changing the loader.

Command:
```bat
python engine\\runtime\\adaln_timestep.py
```


### AdaLN runtime test — confirmed BF16 rejection

Command:
```bat
python engine\\runtime\\adaln_timestep.py
```

Result:
```json
{"status":"error","test":"gguf_adaln_timestep","error_type":"RuntimeError","error":"expected_f32:adaln_single.emb.timestep_embedder.linear_1.weight"}
```

This reproduces the previously identified dtype incompatibility in the actual AdaLN runtime test. The first rejected tensor is `adaln_single.emb.timestep_embedder.linear_1.weight`, whose GGUF descriptor type is BF16. The test stops at this first mismatch; it does not establish whether later tensors or forward execution work.

- [x] Capture the current AdaLN test's first failure against the Sulphur GGUF.
- [ ] Update the AdaLN staging path to safely accept the required GGUF BF16 weights while preserving existing F32 behavior and shape conventions.
- [ ] Re-run the focused AdaLN test and record the next result.



### AdaLN BF16 staging compatibility change

Updated `engine/runtime/adaln_timestep.py` on `lite_sulphur2_video` (commit `4dc0a28`):

- `tensor_cpu()` now accepts F32 and BF16 tensors; other types fail with an explicit `unsupported_adaln_tensor_type` error.
- BF16 values are converted to F32 on CPU before `torch.from_numpy`, then follow the existing `stage_f16()` conversion to the test's FP16 execution dtype.
- Existing F32 behavior and GGUF shape reversal are preserved.
- This is a code change only. It has **not** yet been run locally or validated on CUDA.

Next: pull the branch and rerun the focused AdaLN test once. The next result will determine whether further tensor, shape, or numerical issues remain.


### AdaLN BF16 staging test — raw array shape mismatch

After pulling commit `4dc0a28`, the focused test was rerun:

```json
{"status":"error","test":"gguf_adaln_timestep","error_type":"ValueError","error":"cannot reshape array of size 2097152 into shape (4096,256)"}
```

The BF16 conversion change got past the previous F32-only type rejection, but the GGUF reader's exposed BF16 data array contains 2,097,152 elements where the logical tensor shape requires 1,048,576 values. The current implementation incorrectly treats the raw exposed array as one logical value per element. The exact representation (e.g. byte-oriented storage versus another reader representation) is not yet established; do not guess a reshape or reinterpretation.

Next diagnostic: inspect the failing tensor's GGUF type, logical descriptor shape, `tensor.data.dtype`, and `tensor.data.shape` without reading/printing payload values or moving data to CUDA.


### BF16 raw payload representation confirmed and corrected

The focused tensor diagnostic confirmed:

```json
{"name":"adaln_single.emb.timestep_embedder.linear_1.weight","gguf_type":"BF16","descriptor_shape":[256,4096],"data_dtype":"uint8","data_shape":[4096,512],"data_size":2097152}
```

This establishes that `GGUFReader` exposes BF16 tensor payloads as raw bytes: two uint8 bytes per logical BF16 value. The logical PyTorch-facing shape is the reversed descriptor shape `[4096,256]`; the byte array has twice the final dimension because each value occupies 2 bytes. The earlier direct reshape was therefore incorrect.

Updated `tensor_cpu()` to:
- Validate the raw BF16 byte count against logical element count × 2.
- Reinterpret the bytes as uint16 bit patterns and reshape to the logical tensor shape.
- View those bit patterns as `torch.bfloat16`, then convert to F32 on CPU before the existing FP16 CUDA staging.
- Keep F32 handling unchanged.

Runtime fix commit: `1c93b65ea91dd528cdf6b9e08f45fb5afc039f33`.

This is a source-level correction only; the AdaLN CUDA test has not yet been rerun on the GTX 1650.


### AdaLN timestep execution and learned-table modulation — PASS on GTX 1650

After pulling runtime fix `64f210b`, reran:

```bat
python engine\\runtime\\adaln_timestep.py
```

Result: `status=ok`, `test=gguf_adaln_timestep`, block 1, FP16 CUDA execution.

Verified all eight real GGUF AdaLN modules execute and produce finite outputs:
- Video main: [1,1,9,4096]
- Audio main: [1,1,9,2048]
- Video prompt: [1,1,2,4096]
- Audio prompt: [1,1,2,2048]
- Video AV: [1,1,4,4096]
- Audio AV: [1,1,4,2048]
- A2V gate: [1,1,1,4096]
- V2A gate: [1,1,1,2048]

Applied the actual block-1 learned modulation tables, including separate A2V/V2A scale-shift slices and opposite-modality gate conditioning. All ten combined outputs were finite and had the expected shapes.

Configuration observed:
- `timestep_scale_multiplier=1000.0`
- `av_ca_timestep_scale_multiplier=1000.0`
- `av_ca_factor=1.0`
- Cross-attention AdaLN enabled.
- Prompt AdaLN enabled by model-constructor default (not explicitly present in checkpoint config).

Measured peak CUDA allocated memory: **311,713,792 bytes (~297.1 MiB)**. Test completed successfully on the user's **GTX 1650 4 GB**. This validates the focused AdaLN and learned-table path only; it does not yet validate a complete transformer block.


### Video attention test — launch command correction

The first attempt to launch `video_attn1.py` directly by file path failed before model loading:

```
ModuleNotFoundError: No module named 'engine'
```

Cause: running `python engine\\runtime\\video_attn1.py` places the script directory on the import path, not reliably the repository root required by its absolute `engine.runtime...` imports. This is a launch/invocation error, not a Sulphur model or attention failure.

Use module execution from the repository root instead:

```bat
python -m engine.runtime.video_attn1 "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --block 1 --module attn1 --tokens 8 --context-tokens 8 --frames 2 --latent-height 2 --latent-width 2
```

The explicit Sulphur GGUF path is required because the script's built-in default points to an LTX-2.3 file. The attention test has **not** yet executed; rerun once using the corrected module invocation.


### Video self-attention (`attn1`) — PASS on GTX 1650

Command (module invocation; explicit Sulphur GGUF path):
```bat
python -m engine.runtime.video_attn1 "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --block 1 --module attn1 --tokens 8 --context-tokens 8 --frames 2 --latent-height 2 --latent-width 2
```

Result: `status=ok`, `test=gguf_video_self_attention`, using real GGUF weights from block 1. The video self-attention path completed with gated attention enabled and split video RoPE applied using the latent patch grid. Output shape [1,8,4096], FP16, finite output; checksum 4022.493652. Position geometry [2,2,2], 24 FPS, scale factors [8,32,32], context length 8.

- CUDA device: NVIDIA GeForce GTX 1650.
- Peak allocated CUDA memory: 43,393,024 bytes (~41.4 MiB).
- Peak reserved CUDA memory: 56,623,104 bytes (~54.0 MiB).
- Runtime: 2.89 seconds.
- Allocations were released; post-cleanup allocated memory was 9,568,256 bytes.
- This is a focused `attn1` submodule test, **not** a complete transformer-block forward. Text attention, AV cross-attention, FFN, and block modulation were omitted.

This validates the real Sulphur block-1 video self-attention weights, gate path, RoPE application, and finite output on the GTX 1650. It does not yet validate `attn2` or full-block execution.

- [x] Run focused video `attn1` test with real Sulphur weights.
- [ ] Run focused video `attn2` test.


### Video text cross-attention (`attn2`) — PASS on GTX 1650

Command:
```bat
python -m engine.runtime.video_attn1 "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --block 1 --module attn2 --tokens 8 --context-tokens 8 --frames 2 --latent-height 2 --latent-width 2
```

Result: `status=ok`, `test=gguf_video_text_cross_attention`, using real GGUF weights from block 1. Gated attention enabled; output [1,8,4096], FP16, finite; checksum -517.665405. As expected for this cross-attention path, RoPE was not applied. Self-attention, RoPE, AV cross-attention, FFN, and block modulation were omitted.

- CUDA device: NVIDIA GeForce GTX 1650.
- Peak allocated CUDA memory: 43,458,560 bytes (~41.4 MiB).
- Peak reserved CUDA memory: 56,623,104 bytes (~54.0 MiB).
- Runtime: 2.342 seconds.
- Allocations were released; post-cleanup allocated memory was 9,568,256 bytes.

This validates the focused video text cross-attention `attn2` path with real Sulphur block-1 weights. It does not validate the full block or AV cross-attention.

- [x] Run focused video `attn2` test with real Sulphur weights.
- [ ] Test audio self-attention paths.


### Audio self-attention + text cross-attention prefix — PASS on GTX 1650

Command:
```bat
python -m engine.runtime.audio_block_prefix "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --block 1 --tokens 8 --context-tokens 8
```

Result: `status=ok`, `test=gguf_audio_block_prefix`, using real GGUF weights from block 1. Executed audio self-attention with 1D split temporal RoPE and AdaLN residual, followed by audio text cross-attention with AdaLN residual. Output [1,8,2048], FP16, finite; checksum -45.925537. Audio positions came from causal audio patchifier bounds; RoPE theta 10000, max position 20.0, frequency count 1024.

- CUDA device: NVIDIA GeForce GTX 1650.
- Peak allocated CUDA memory: 18,616,832 bytes (~17.8 MiB).
- Peak reserved CUDA memory: 23,068,672 bytes (~22.0 MiB).
- Runtime: 0.945 seconds.
- Allocations released; after-cleanup allocated memory 9,568,256 bytes.
- Synthetic inputs: audio tokens, text context, timestep modulation.
- Omitted: video stream, bidirectional AV cross-attention, video FFN, audio FFN. This is not a full transformer-block forward.

This validates the focused audio self-attention and audio text cross-attention prefix using real Sulphur block-1 weights on the GTX 1650.

- [x] Run audio self-attention + text cross-attention prefix.
- [ ] Test bidirectional audio/video cross-attention.


### Bidirectional audio/video cross-attention — PASS on GTX 1650

Command:
```bat
python -m engine.runtime.bidirectional_av_cross_attention "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --block 1 --video-tokens 8 --audio-tokens 8 --fps 24
```

Result: `status=ok`, `test=gguf_bidirectional_av_cross_attention`, using real GGUF weights from block 1. Both directions executed: audio-to-video queries and video-to-audio queries, each using the pre-cross snapshots, with per-modality AV AdaLN modulation and gated residuals. Output shapes: video [1,8,4096], audio [1,8,2048], FP16, finite; checksum 193.342255.

- CUDA device: NVIDIA GeForce GTX 1650.
- Peak allocated CUDA memory: 26,850,304 bytes (~25.6 MiB).
- Peak reserved CUDA memory: 39,845,888 bytes (~38.0 MiB).
- Runtime: 1.14 seconds.
- Allocations released; after-cleanup allocated memory 9,576,448 bytes.
- Synthetic inputs: video/audio tokens, cross scale-shift and gate timestep modulation, and temporal positions.
- Omitted: video self/text attention, audio self/text attention, video FFN, audio FFN. This is not a full transformer-block forward.

This validates both focused AV cross-attention directions and their AV modulation/residual paths using real Sulphur block-1 weights on the GTX 1650.

- [x] Run bidirectional AV cross-attention test.
- [ ] Test video and audio FFNs.


### Video and audio FFNs — PASS on GTX 1650

Command:
```bat
python -m engine.runtime.video_audio_ffn "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --block 1 --tokens 8 --audio-tokens 8
```

Result: `status=ok`, `test=gguf_video_audio_ffn`, using real GGUF FFN weights and per-modality scale/shift tables from block 1. Both video and audio FFN paths executed with tanh-approximate GELU and gated residuals. Output shapes: video [1,8,4096], audio [1,8,2048], FP16, finite; checksum 2352.3125.

- CUDA device: NVIDIA GeForce GTX 1650.
- Peak allocated CUDA memory: 144,777,216 bytes (~138.1 MiB).
- Peak reserved CUDA memory: 159,383,552 bytes (~152.0 MiB).
- Runtime: 3.336 seconds.
- Allocations released; after-cleanup allocated memory 9,601,024 bytes.
- Synthetic inputs: video/audio tokens and timestep modulation.
- This is an FFN-stage diagnostic, not a full transformer-block forward.

This validates both modality FFNs and their AdaLN/gated residual paths using real Sulphur block-1 weights on the GTX 1650.

- [x] Run video and audio FFN test.


### Combined video block prefix — PASS on GTX 1650

Command:
```bat
python -m engine.runtime.video_block_prefix "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --block 1 --tokens 8 --context-tokens 8 --frames 2 --latent-height 2 --latent-width 2
```

Result: `status=ok`, `test=gguf_video_block_prefix`, using real GGUF weights from block 1. Sequentially executed video self-attention with AdaLN/residual followed by video text cross-attention with AdaLN/residual. Output [1,8,4096], FP16, finite; checksum 785.435059.

- CUDA device: NVIDIA GeForce GTX 1650.
- Peak allocated CUDA memory: 44,376,576 bytes (~42.3 MiB).
- Peak reserved CUDA memory: 58,720,256 bytes (~56.0 MiB).
- Runtime: 1.805 seconds.
- Allocations released; after-cleanup allocated memory 9,568,256 bytes.
- Synthetic inputs: video tokens, text context (8 tokens), timestep modulation, and 2x2x2 latent patch geometry.
- Omitted: audio self/text attention, bidirectional AV cross-attention, and both FFNs. This remains a video-prefix integration test, not a full transformer-block forward.

This validates the combined video self-attention/text-cross-attention prefix using real Sulphur block-1 weights on the GTX 1650.

- [x] Run combined video block-prefix test.


### Complete paired-stream transformer block 1 — PASS on GTX 1650

Command:
```bat
python -m engine.runtime.sequential_paired_stream "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --blocks 1 --video-tokens 8 --audio-tokens 8 --context-tokens 8 --frames 2 --latent-height 2 --latent-width 2
```

Result: `status=ok`, `test=gguf_sequential_paired_stream`, one complete paired-stream transformer block executed with real GGUF weights (`blocks_completed=[1]`). The sequence included video self-attention, video text cross-attention, audio self-attention, audio text cross-attention, simultaneous bidirectional AV cross-attention, and both modality FFNs. Output shapes: video [1,8,4096], audio [1,8,2048], FP16, finite; checksum 3884.778625.

- CUDA device: NVIDIA GeForce GTX 1650 (4 GiB).
- Peak allocated CUDA memory: 145,700,352 bytes (~139.0 MiB).
- Peak reserved CUDA memory: 192,937,984 bytes (~184.0 MiB).
- Largest single staged matrix: 134,217,728 bytes (128 MiB).
- Minimum free CUDA memory: 3,247,177,728 bytes.
- Process RSS peak: 15,708,160 bytes (~15.0 MiB); minimum system-available RAM: 6,838,272,000 bytes.
- Runtime: 5.779 seconds.
- Per-block GPU weight release and final cleanup both passed; final allocated CUDA memory 9,568,256 bytes.
- Conditioning and text contexts were synthetic; this test does not validate real Gemma/connector conditioning or production-length token geometry.

This is the first successful complete paired-stream transformer-block execution with real Sulphur GGUF block weights on the GTX 1650.

- [x] Execute one complete paired-stream transformer block.


### Real production conditioning + complete paired-stream block 1 — PASS on GTX 1650

Command:
```bat
python -m engine.runtime.sequential_paired_stream "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --real-conditioning --blocks 1 --video-tokens 8 --audio-tokens 8 --frames 2 --latent-height 2 --latent-width 2 --gpu-layers 15
```

Result: `status=ok`, `test=gguf_sequential_paired_stream`, one complete real Sulphur block executed with real production conditioning.

Conditioning path verified end-to-end:
- Real Gemma layer capture.
- Real aggregate projection.
- Real connector weights read from the Sulphur GGUF.
- Video context [1,1024,4096]; audio context [1,1024,2048].
- Attention mask was boolean and all valid.
- The connector output was finite and successfully consumed by the paired-stream block.

The initial video/audio tokens and timestep modulation remained synthetic. Output shapes were video [1,8,4096] and audio [1,8,2048], FP16, finite; checksum 4128.415771.

- CUDA device: NVIDIA GeForce GTX 1650 (4 GiB).
- Peak allocated CUDA memory: 158,184,960 bytes (~150.9 MiB).
- Peak reserved CUDA memory: 226,492,416 bytes (~216.0 MiB).
- Largest staged matrix: 134,217,728 bytes (128 MiB).
- Minimum free CUDA memory: 3,211,526,144 bytes.
- Process RSS peak: 16,506,880 bytes (~15.7 MiB).
- Minimum system-available RAM: 7,781,822,464 bytes.
- Runtime: 55.732 seconds.
- Per-block GPU weight release and final cleanup passed; final allocated CUDA memory 9,568,256 bytes.

This confirms that real Gemma capture, projection, and Sulphur connector conditioning are compatible with the tested one-block paired-stream path. It does not yet validate multiple separated transformer blocks with production conditioning, real initial latents, or production token geometry.

- [x] Run one complete paired-stream block with real production conditioning.
- [ ] Run multiple separated real transformer blocks with real conditioning to verify repeated weight staging, boundary cleanup, and persistent 1,024-token contexts.


## Four separated real paired-stream blocks with production conditioning — PASS
- Command:
  ```bat
  python -m engine.runtime.sequential_paired_stream "C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf" --real-conditioning --blocks 0,1,24,47 --video-tokens 8 --audio-tokens 8 --frames 2 --latent-height 2 --latent-width 2 --gpu-layers 15
  ```
- Result: `status=ok`, `test=gguf_sequential_paired_stream`; four complete real GGUF transformer blocks executed: `[0,1,24,47]`.
- Production conditioning passed again: real Gemma capture, real aggregate projection, real connector weights; video context [1,1024,4096], audio context [1,1024,2048], all-valid attention mask.
- Synthetic latent inputs and timestep modulation; 8 video and 8 audio tokens. This is not a full-resolution generation test.
- Output shapes video [1,8,4096], audio [1,8,2048], FP16, finite; checksum 18988.942871.
- GTX 1650 4 GiB: peak allocated 158,184,960 bytes (~150.9 MiB); peak reserved 226,492,416 bytes (~216 MiB); minimum free CUDA memory 3,211,526,144 bytes.
- Process RSS peak 1,164,566,528 bytes (~1.08 GiB); minimum system available RAM 6,993,838,080 bytes (~6.51 GiB).
- Per-block GPU weight release and final cleanup passed; final allocated CUDA memory 9,568,256 bytes; final reserved 23,068,672 bytes.
- Runtime 65.406 seconds.
- Peak CUDA allocated/reserved and largest staged matrix matched the preceding one-block real-conditioning run, providing evidence that the tested sequential staging kept GPU peak bounded across these four separated blocks.


## All 48 real paired-stream transformer blocks with production conditioning — PASS
- Command:
  ```bat
  python -m engine.runtime.sequential_paired_stream "C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf" --real-conditioning --blocks 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47 --video-tokens 8 --audio-tokens 8 --frames 2 --latent-height 2 --latent-width 2 --gpu-layers 15
  ```
- Result: `status=ok`; all 48 real GGUF transformer blocks completed in order, `[0..47]`.
- Production conditioning passed: real Gemma capture, aggregate projection and connector weights; contexts video [1,1024,4096], audio [1,1024,2048], all-valid attention mask.
- Small synthetic latent inputs: 8 video tokens and 8 audio tokens; synthetic timestep modulation. This is full-depth transformer execution, not production-resolution generation.
- Output shapes video [1,8,4096], audio [1,8,2048], FP16, finite; checksum 56007.239258.
- GTX 1650 4 GiB: peak allocated 158,184,960 bytes (~150.9 MiB); peak reserved 226,492,416 bytes (~216 MiB); minimum free CUDA memory 3,211,526,144 bytes.
- Process RSS peak 1,916,547,072 bytes (~1.78 GiB); minimum system available RAM 6,117,933,056 bytes (~5.70 GiB).
- All block GPU weights released at every boundary; final cleanup passed; final allocated CUDA memory 9,568,256 bytes and reserved 23,068,672 bytes.
- Working-set trim interval 7, with 7 successful trim events.
- Runtime 231.345 seconds.
- Peak CUDA allocation remained identical to the previous four-block run, supporting bounded per-block GPU staging across all 48 blocks in this small-token test.

## Real timestep/AdaLN integration

- Added `--real-timestep-modulation` to `engine/runtime/sequential_paired_stream.py`.
- The runner now reuses the verified `adaln_timestep.py` implementation to execute all eight real Sulphur GGUF timestep/AdaLN modules once, then shares their outputs across transformer blocks.
- Real video/audio main modulation, prompt modulation, both AV scale/shift paths, and opposite-modality AV gates are wired into the existing paired-stream block forward. The AV gate tensors are reshaped to the rank expected by the residual gate path.
- Existing synthetic-modulation behavior remains the default when the flag is omitted. No block weights, conditioning code, or production generation pipeline were changed.
- Implementation commits: `093d955` (integration), `a8a9cf2` (AV gate rank correction).
- Next validation: run the existing 48-block + real Gemma conditioning pass at the already-proven 8-token geometry, adding `--real-timestep-modulation`. This is one integration test; no larger-token benchmark is requested.


### Real conditioning + real timestep/AdaLN + complete paired-stream block 0 — PASS

- Command:
  ```bat
  python -m engine.runtime.sequential_paired_stream "C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf" --real-conditioning --real-timestep-modulation --blocks 0 --video-tokens 8 --audio-tokens 8 --frames 2 --latent-height 2 --latent-width 2 --gpu-layers 15
  ```
- Result: `status=ok`, `test=gguf_sequential_paired_stream`; exactly block 0 completed using real GGUF weights.
- Real production conditioning passed: Gemma capture, aggregate projection, connector weights; video context [1,1024,4096], audio context [1,1024,2048], all-valid attention mask.
- Real timestep modulation passed: all eight real GGUF AdaLN modules; main, prompt, cross-attention AdaLN and AV modulation outputs finite. Timestep and AV scale multipliers both 1000.
- Initial video/audio tokens and the reported timestep-modulation inputs remain synthetic; output shapes video [1,8,4096], audio [1,8,2048], FP16, finite; checksum -2603.203735.
- GTX 1650 4 GiB: peak allocated CUDA memory 157,263,360 bytes (~150.0 MiB); peak reserved 394,264,576 bytes (~376 MiB); largest single matrix 134,217,728 bytes (128 MiB); minimum free CUDA memory 3,043,753,984 bytes.
- Minimum system available RAM 7,595,197,440 bytes (~7.07 GiB). Reported process RSS peak 16,191,488 bytes.
- Block GPU weights released at the boundary; final cleanup passed; final allocated CUDA memory 9,568,256 bytes; final reserved 23,068,672 bytes.
- Runtime 59.006 seconds.
- This validates the real-conditioning + real-AdaLN integration through one complete paired-stream block. The previously completed 48-block test used synthetic timestep modulation; repeating all 48 blocks is not required for this focused integration check.

**Next step:** proceed to the next implementation task using this passing one-block integration baseline. Do not repeat the 48-block run unless a later change specifically affects multi-block sequencing or cleanup.


### Input projection test — first attempt failed; GGUF quantized-weight handling fixed

- Test command: `python -m engine.runtime.transformer_input_projection`.
- Initial result: `expected_f32:patchify_proj.weight`.
- Cause: the test incorrectly assumed the real GGUF patchify projection weights were F32. The model stores this projection in a quantized GGUF tensor format.
- Fix: input projection loading now uses the GGUF `dequantize` implementation for non-F32 tensors, while retaining direct F32 handling. Tensor shape, element count, and finite-value checks remain enforced.
- Fix commit: `3433e5d`.
- Next: rerun this same focused projection test only; no transformer-block rerun.


### Real video/audio input projections at 512×288, 73 frames — PASS

- Test: `python -m engine.runtime.transformer_input_projection`.
- Uses real Sulphur GGUF patchify projection weights with synthetic FP16 latent tensors and audited VAE geometry; does not instantiate either VAE or execute transformer blocks.
- Video latent [1,128,10,9,16] → 1,440 tokens [1,1440,128] → real video projection output [1,1440,4096].
- Audio latent [1,8,76,16] → 76 tokens [1,76,128] → real audio projection output [1,76,2048].
- Checkpoint weights: video patchify BF16 [4096,128], bias F32 [4096]; audio patchify BF16 [2048,128], bias F32 [2048]. Both AdaLN linear weights also confirmed BF16 with expected dimensions.
- Config confirmed: timestep scale 1000, AV timestep scale 1000, cross-attention AdaLN enabled, prompt AdaLN enabled, split RoPE.
- All projected outputs finite; FP16; peak CUDA allocated 53,016,576 bytes (~50.6 MiB).
- This validates real input projection at the 512×288 / 73-frame latent geometry. Latent values remain synthetic; no VAE encoding or denoising was performed.


### Production-geometry paired-stream block 0 — PASS

- Test: `python -m engine.runtime.sequential_paired_stream ... --real-conditioning --real-timestep-modulation --blocks 0 --video-tokens 1440 --audio-tokens 76 --frames 10 --latent-height 9 --latent-width 16 --gpu-layers 15`.
- Executed one complete real GGUF paired-stream transformer block at the 512×288 / 73-frame token geometry established by the input-projection test: video [1,1440,4096], audio [1,76,2048].
- Real Gemma capture, aggregate projection, connector weights, all-valid 1024-token contexts, and all eight real GGUF AdaLN paths passed. Prompt and cross-attention AdaLN enabled.
- Initial video/audio tokens and timestep modulation inputs remain synthetic; the test validates the real block and production conditioning/modulation integration, not a complete denoising step.
- FP16 outputs finite; checksum -483070.720825.
- Peak CUDA allocated 257,858,048 bytes (~245.8 MiB); peak reserved 396,361,728 bytes (~378 MiB); largest single GPU matrix 128 MiB; minimum free VRAM ~2.83 GiB.
- Block GPU weights released at the boundary; final cleanup returned allocated VRAM to 9,568,256 bytes (~9.1 MiB). Runtime 57.303 seconds.


### Production-geometry representative paired-stream blocks 0, 1, 24, 47 — PASS

- Test: `python -m engine.runtime.sequential_paired_stream ... --real-conditioning --real-timestep-modulation --blocks 0,1,24,47 --video-tokens 1440 --audio-tokens 76 --frames 10 --latent-height 9 --latent-width 16 --gpu-layers 15`.
- Four representative real GGUF blocks, including both endpoints and interior blocks, completed at production token geometry: video [1,1440,4096], audio [1,76,2048].
- Real Gemma capture, aggregate projection, connector weights, 1024-token contexts, and all eight real GGUF AdaLN paths passed; prompt and cross-attention AdaLN enabled.
- Initial latent tokens and timestep modulation inputs remain synthetic; this validates representative real block execution, not a full denoising pass.
- FP16 outputs finite; checksum 2841927.898438.
- Peak CUDA allocated 260,217,344 bytes (~248.2 MiB); peak reserved 482,344,960 bytes (~460 MiB); largest single GPU matrix 128 MiB; minimum free VRAM ~2.75 GiB.
- Process RSS peaked at ~2.66 GiB; minimum system available RAM ~5.64 GiB.
- GPU block weights released at every boundary; final cleanup returned allocated VRAM to ~9.1 MiB. Runtime 73.690 seconds.



### Production-geometry 48-block command — harness failure; fixed

- The attempted command used `--blocks all`, but `parse_blocks()` accepted only comma-separated integer indices and raised `ValueError` before any transformer block ran. This was a test-harness argument-parsing defect, not a model/VRAM failure.
- The exception handler then raised a second `NameError`: the timer was stored as `args.started` while the handler referenced an undefined local `started`.
- Fix: `parse_blocks("all")` now expands to block indices 0–47; invalid values produce a concise, explicit argument error. The timer is now initialised as a local before entering the guarded execution path, so error reporting cannot mask the original exception.
- Fix commit: `65f67ff`.
- No transformer execution occurred in the failed attempt. No model result should be inferred from it.
- Next command: rerun the same requested production-geometry 48-block test after pulling the fix.



### Follow-up timer attribute failure — fixed

- After the `--blocks all` parser fix, the run advanced for 55.033 seconds and then failed because `run()` reads `args.started`, while the previous correction initialised only the local `started` variable in `main()`.
- Fix: initialise both `started` and `args.started` before calling `run(args)`. This preserves elapsed-time reporting in both the runner and exception handler.
- No transformer block completion was reported for this attempt; the failure occurred at runner setup after earlier initialization work.
- Fix commit: `e31a81b`.
- Next: pull and rerun the same command; no changes to model math or block execution.


## Full production-geometry paired-stream run — all 48 blocks PASS

- Test: `engine.runtime.sequential_paired_stream`, `--real-conditioning --real-timestep-modulation --blocks all`.
- Geometry: video tokens 1440, audio tokens 76, 10 latent frames, latent 9×16 (512×288 / 73-frame target geometry).
- Real execution: all 48/48 GGUF transformer blocks; real Gemma capture, aggregate projection, connector weights, and all eight real GGUF AdaLN paths.
- Synthetic inputs remain: initial video/audio tokens and video/audio/AV timestep modulation inputs. This is a complete paired-stream transformer execution test, not a full denoising/generation test.
- Outputs: video [1,1440,4096], audio [1,76,2048], FP16, finite; checksum 2493696.984375.
- GTX 1650 memory: peak allocated 260,217,344 bytes (~248.2 MiB); peak reserved 482,344,960 bytes (~460 MiB); largest single GPU matrix 128 MiB; minimum free VRAM 2,955,673,600 bytes (~2.75 GiB).
- System memory: peak process RSS 3,644,997,632 bytes (~3.40 GiB); minimum available system RAM 5,088,813,056 bytes (~4.74 GiB).
- Cleanup: per-block GPU weights released at every boundary; final allocated VRAM returned to 9,568,256 bytes (~9.1 MiB), reserved 23 MiB.
- Working-set trimming supported; 7 trim events; elapsed 282.14 seconds.
- Result: PASS. This also verifies the `--blocks all` parser and timer/error-reporting fixes.


## First complete real-input-conditioned T2V generation — PASS

- Test: `python -m engine.t2v_pipeline --steps 2 --width 512 --height 288 --frames 73 --fps 24 --output outputs/debugging/sulphur2_t2v_2step.mp4`.
- End-to-end result: PASS. Produced a verified MP4 with 73 video frames at 512×288 / 24 FPS and stereo audio at 48 kHz (144,480 samples); output size 1,190,031 bytes.
- Real conditioning: isolated Gemma child process produced finite [1,1024,6144] context and all-valid [1,1024] mask. Child exited before transformer GGUF reader opened; llama_cpp was absent from the transformer process.
- Real model inputs and execution: Gaussian video/audio latents, both input projections, video/audio self-RoPE, video cross-RoPE, all eight real AdaLN paths, real Gemma projection/connector context, real video/audio output heads, and real output timestep embeddings.
- Production geometry: video latent [1,128,10,9,16] / 1440 tokens; audio latent [1,8,76,16] / 76 tokens.
- Sampling: 2 steps, sigma schedule [1.0, 0.975, 0.0], finite at every step; both modalities updated at both steps. All 96/96 block-step pairs completed. Final latent updates verified; checksum 3931.050781.
- Decode/export: standalone video VAE output [1,73,288,512,3]; standalone audio VAE output [1,2,144480] at 48 kHz; FFmpeg mux verified both streams.
- GTX 1650: peak CUDA allocated 307,331,584 bytes (~293 MiB); peak reserved 664,797,184 bytes (~634 MiB); minimum free VRAM 2,773,221,376 bytes (~2.58 GiB); final allocated after cleanup 9,568,256 bytes (~9.1 MiB).
- System RAM: process RSS 3,669,651,456 bytes (~3.42 GiB); minimum available system RAM 4,222,671,872 bytes (~3.93 GiB).
- Elapsed 554.011 seconds (~9m14s).
- Scope: this is the first complete real-input-conditioned two-step T2V generation and media-export pass. The 2-step sigma schedule is a resampled distilled schedule, not the canonical eight-step schedule.


## Beta app I2V integration failure — shared pipeline projection fix

- User tested the existing `beta_app.py`; the app correctly dispatched through `pipelines.I2VPipeline` and `pipelines.runtime.i2v_core`. The failure was not an app-routing problem.
- Failure: `pipelines/runtime/transformer_input_projection.py:f32_tensor` rejected the real Sulphur `patchify_proj.weight` because it assumed every input projection weight was GGUF F32.
- The equivalent engine-side projection implementation had already been corrected to dequantize non-F32 GGUF tensor types, but the reusable pipeline copy had not received that fix.
- Fix: the shared `pipelines/runtime/transformer_input_projection.py` now uses `gguf.quants.dequantize` for non-F32 tensors, validates the decoded element count and finite values, reshapes using GGUF dimensions, and returns CPU float32 tensors before staging to the active device. F32 tensors retain the direct path.
- Code commit: `838bf4b2d0666f098187e24d4d044eb8b3849fb4`.
- This shared fix covers both reusable T2V and I2V pipeline input projections; no duplicate Sulphur-only projection path was added.
- `beta_app.py` already imports and invokes `pipelines.T2VPipeline` / `pipelines.I2VPipeline`; it remains the intended UI entry point.
- Status: fix committed; focused real-GGUF input-projection verification is the next check. The user's failed I2V attempt did not complete transformer sampling.


### Shared reusable-pipeline input projection verification — PASS

- Ran `python -m pipelines.runtime.transformer_input_projection` after commit `838bf4b`.
- Result: `gguf_transformer_input_projection` PASS using the real Sulphur GGUF.
- Confirmed both quantized BF16 patchify weights are dequantized correctly: video [4096,128] → [1,1440,4096], audio [2048,128] → [1,76,2048]. Both biases remain F32.
- Production latent geometry: video [1,128,10,9,16] / 1,440 tokens; audio [1,8,76,16] / 76 tokens.
- Both projection outputs are finite FP16. Peak CUDA allocated: 53,016,576 bytes (~50.6 MiB).
- This verifies the corrected shared projection module used by both reusable pipelines. Next validation is an actual I2V job launched from `beta_app.py`.


### Beta app I2V retry — AdaLN BF16 loading fix

- The reusable I2V pipeline passed image encoding and cached text conditioning, then failed at the first sampling step with `expected_f32:adaln_single.emb.timestep_embedder.linear_1.weight`.
- Cause: `pipelines/runtime/adaln_timestep.py:tensor_cpu` still accepted only F32, while the real Sulphur AdaLN timestep-embedder weights are BF16. The standalone engine implementation already handled BF16, but the reusable pipeline copy had not been brought into parity.
- Fix: the reusable pipeline now restores GGUF BF16 byte payloads to their original 16-bit bit patterns, converts them to float32 for CPU staging, retains the F32 path, rejects unsupported tensor types, validates BF16 payload sizes, and checks finiteness.
- Code commit: `862801d7a37ff891ba06d6e187d36cf8f4101091`.
- The previous I2V attempt did not enter transformer sampling; no generation result is inferred.
- Next validation: retry the same I2V job in `beta_app.py`. No separate test is required before this retry.

### Standard LTX-2.3 LoRA mapping against Sulphur 2 — PASS

- The adapter uses the standard `lora_unet_model_` key prefix and standard LTX-2.3 transformer target names; Sulphur-trained adapters do not require a separate prefix.
- Fixed the over-escaped block-index regex in the shared canonical mapper (code commit `76d949f8240f86cb0115f8b607e9ccb7078d4389`).
- Re-ran `python debugging\\test_uni_lora.py` against the real Sulphur 2 Q4_K_M GGUF and `plora_sulfer_v1.2.safetensors`.
- Result: PASS; 576 adapter pairs, 576 transformer targets matched, 0 unmatched, 0 shape mismatches, 0 unpaired keys, and 0 unsupported adapter markers.
- Numeric projection test passed for `transformer_blocks.13.attn1.to_gate_logits`: finite adapted output and non-zero delta norm `0.1375523` at strength 1.0 (rank 48, alpha 48).
- This verifies canonical target mapping, shape compatibility, and numeric adapter application without loading the full transformer or modifying files. Visual verification through `beta_app.py` remains outstanding.


### Beta app LoRA loader format mismatch — fixed

- User tested the real I2V path in `beta_app.py`; initialization failed with `lora_adapter_targets_not_found` in `pipelines/runtime/lora.py:LoRAStore`.
- Cause: the universal diagnostic had correctly recognized this adapter's `.lora_down.weight / .lora_up.weight` tensors, but the reusable pipeline loader only discovered `.lora_A.weight / .lora_B.weight` tensors. Therefore its adapter-stem set was empty before transformer execution. The earlier claim that the app was ready was premature.
- Fix: shared `LoRAStore` now discovers and loads both standard A/B and down/up tensor suffix pairs, retaining each source format per adapter target. Existing canonical `lora_unet_model_` target mapping, alpha/rank scaling, shape checks, and projection application remain shared by T2V and I2V.
- Code commit: `d21951bea5788210fc3b9d09ff7376e2699ab93b`.
- The prior 576/576 diagnostic pass verified mapping and numeric projection, but did not exercise this pipeline loader's tensor-format discovery. Visual/app-level verification is still pending.
- Next: pull and retry the same I2V LoRA generation in `beta_app.py`; no new diagnostic command is needed first.

## Isolated reusable-pipeline latent-tail extension prototype — implementation ready, not yet run

- Created `temp_tests/debugging/test_t2v_pipeline.py` from the existing `debugging/test_t2v_pipeline.py` harness, then changed only the isolated copy to exercise continuation.
- The prototype calls the existing reusable `T2VPipeline` twice; it does not fork or route through the standalone `engine.t2v_pipeline`.
- The reusable T2V API now optionally returns final CPU video/audio latents, accepts paired video/audio context latents, can skip intermediate VAE decoding, and can override the continuation audio-token count.
- During continuation, the supplied context is noised with one fixed noise tensor at each sigma level and restored to the matching next-sigma context after every denoising step. At sigma zero the prefix is restored to the original clean context latents. Context is therefore retained rather than regenerated.
- Video self-RoPE, video-to-audio cross-RoPE, and audio RoPE now accept absolute latent start indices. The continuation uses the original timeline positions rather than restarting temporal positions at zero.
- Prototype geometry: initial 121 frames at 24 FPS; retain the final 6 video latents and 50 audio latents (approximately 2 seconds); continuation geometry 113 frames, with 9 new video latents and 75 new audio latents (approximately 3 seconds). The test merges only the continuation suffix with the original latent sequence, then decodes the combined sequence once.
- Expected merged geometry: 25 video temporal latents (193 decoded frames) and 201 audio temporal latents. The VAE causal boundary conventions may leave a small sub-frame audio/video duration difference.
- Implementation commits: `d7ffdf0`, `0135ae5`, `0465bc3`, `6724edf`, `f493b72`, `00009e0`, `0d201ba`, `5733777`.
- Status: implementation and isolated test harness committed; no CUDA continuation test has run yet. The existing reusable T2V generation path remains unchanged when the new optional arguments are omitted.


## Working-set trim interval correction

- Updated `pipelines/t2v_pipeline.py` so `trim_working_set()` runs once per 7 completed transformer block executions, using the cumulative block-pair counter across sampling steps.
- It no longer runs after every block. The existing per-block GPU cleanup/finite checks are unchanged.
- Commit: `861c0509500c0f73a8b1e0a1edfbd46fc82206d3`.
- Runtime verification is pending.


## I2V working-set trim interval correction

- Corrected both `pipelines/runtime/i2v_core.py` (reusable I2V pipeline) and `engine/i2v_pipeline.py` to follow the established seven-block cadence.
- Windows `trim_working_set()` now runs after each 7 completed transformer block executions, using the cumulative completed-pair counter across sampling steps, rather than after every block.
- Per-block CUDA cleanup, synchronization, finite checks, and allocation-baseline checks remain unchanged. A final-boundary trim is not added by this change.
- Code commits: `db8ab118fff6e538483ca17cc5d1d1c0399a2a59`, `21c192ba50eacdfaf112e07366992a604fc8c248`.
- Runtime timing has not yet been verified.


## Latent-tail extension test — structural PASS, visual FAIL

- User ran `temp_tests/debugging/test_t2v_pipeline.py` on the local GTX 1650.
- Structural result: PASS. Initial video/audio latents were [1,128,16,9,16] and [1,8,126,16]. The continuation preserved 6 video and 50 audio context latents exactly (maximum preservation error 0.0), then appended 9 video and 75 audio latents.
- Merged result: video [1,128,25,9,16], audio [1,8,201,16]; decoded to 193 frames at 512×288 / 24 FPS with valid video and audio streams. Both VAE decode stages completed. Runtime 1,301.3 seconds.
- Visual result: FAIL. User screenshots show the initial five seconds are visually coherent, while the appended three seconds have severe colour distortion (red/orange clipping) and horizontal banding. The failure begins at the extension boundary.
- The exact context-prefix equality check proves only that the retained prefix was copied unchanged; it does not validate the newly generated suffix. Finite latent checks and successful VAE decode likewise do not establish visual quality.
- Current evidence does not yet isolate the cause. The continuation uses the same two-step sigma schedule as the initial pass, a new seed, fixed-noise context preservation, and absolute temporal RoPE offsets. Do not label this a successful extension.
- The latent-tail extension remains a known visual failure; no active diagnostic harness is retained.


## Gemma long-prompt layer-capture batch fix

- Diagnosed the conditioning failure where Gemma tokenized 270 prompt positions but layer capture returned 14: `GEMMA_N_BATCH=256` split the prompt into 256 + 14, while the capture API exposed only the final decode batch.
- Updated `conditioning/conditioning_v23.py` to set the decode batch to at least the configured context size, keeping every supported prompt position in one capture batch. Added an explicit error when token count exceeds `GEMMA_N_CTX`, with the setting to increase.
- This addresses prompts up to the configured context window; the current setting is 512 tokens. Local validation is pending.


## Gemma long-prompt capture fix — local conditioning verification

- User reran the T2V pipeline with the updated single-batch Gemma capture.
- Result: conditioning completed successfully for the longer timestamped prompt; prompt-cache MISS, Gemma preparation completed, and final prepared conditioning was saved.
- The pipeline proceeded into transformer sampling (step 1/2, block 1/48; 1/96 block-step pairs). This confirms the previous 270-token / 14-token capture-shape failure is resolved for this prompt.
- At the reported point, sampling was still in progress; this is not yet a complete T2V generation pass.
- Observed progress: sampling began at 52.9 seconds elapsed; first block-step progress reported 10 seconds elapsed and ETA 16:09.

## Enhanced-prompt T2V end-to-end verification — PASS

- User ran `local_t2v.py` with the enhanced timestamped prompt after the Gemma long-prompt capture batch fix.
- Conditioning: prompt-cache MISS; Gemma prompt preparation completed and final prepared conditioning was saved. LoRA disabled for this run.
- Sampling: 2 steps across 48 transformer blocks; all 96/96 block-step pairs completed. Reported sampling elapsed time: 11m03s.
- Decode/export: complete. Output MP4: `C:\\Users\\User\\Desktop\\tests\\lite_video\\outputs\\t2v_test_383007983.mp4`; 145 video frames at 544×256 / 24 FPS, with stereo 48 kHz audio (288,480 samples). Both video and audio streams verified; file size 310,376 bytes.
- Total reported elapsed time: 752.5 seconds (12m32.5s); decoding stage began at 718.1 seconds.
- Result: complete end-to-end T2V PASS. This confirms the longer enhanced prompt works beyond conditioning and through all transformer block-step pairs, VAE decoding, and audio/video mux/export. This is a successful media-generation result, not a visual-quality assessment; the user has not yet reported subjective review of the MP4.


### 2026-12-15 — I2V sampling progress metadata parity

- Fixed `pipelines/runtime/i2v_core.py` to emit the same block-progress fields as the working T2V sampler: `completed_blocks`, `total_blocks`, and `last_block`, alongside block-step totals, memory statistics, and elapsed time.
- The beta Studio logger reads those three fields to display the current block and its position as `(n/48)`. Their absence in I2V caused the displayed `(?/?)` even though the sampler was reporting the step and completed block-step pairs correctly.
- Code pushed to `lite_sulphur2_video`: `7d51083d4821a5f2834cb8065d31afbce20f35ce`.
- Local Windows I2V run is pending; verify that the block position now displays `(1/48)` and increments through the run.


### LoRA stacking branch — initial implementation (2026-12-15)

- Work is isolated on `sulphur-2-dev`; the working single-LoRA loader remains available.
- Added additive `LoRAStack` support to the reusable T2V and I2V runtimes. Each adapter contributes its own alpha/rank-scaled delta to the active GGUF projection; no weight merging or full-transformer GPU loading is introduced.
- The pipeline API accepts one adapter path or an ordered list. A scalar strength applies to all adapters; a strength list allows per-adapter scaling.
- Added `temp_tests/lora_stack_tests.py` for CPU-only synthetic adapter validation; the obsolete `temp_tests/test_transformer.py` was removed.
- CPU-only stack test: PASS on Windows (2026-12-15), 8/8 checks; two synthetic adapters; no CUDA or full transformer load. Real-adapter T2V/I2V generation remains pending.


## 2026-12-16 — ComfyUI conditioning node added
- Added the first registered node, Sulphur 2 Text Conditioning, with multiline prompt input, a standard CONDITIONING output, and a STRING diagnostics output.
- Gemma/llama.cpp execution is isolated in a spawned worker. Only CPU conditioning tensors cross into ComfyUI; the worker exits before downstream sampling.
- The user selects Gemma from models/text_encoders, the aggregate connector projection from models/clip, and the Sulphur 2 GGUF connector-weight source from models/diffusion_models. File discovery uses ComfyUI folder_paths; no absolute model paths are taken from management/settings.py. ComfyUI owns prompt caching, with selected model asset fingerprints in IS_CHANGED.
- Local validation is still required. The Sulphur 2 GGUF connector tensor compatibility with the existing aggregate projection/connector path has not yet been demonstrated by a ComfyUI run.


### 2026-12-16 — ComfyUI startup import fix
- Fixed the optional `management.local_settings` import in `management/settings.py`. A clean checkout without that machine-local file previously raised ImportError and prevented ComfyUI from registering the custom node.
- The loader now uses `importlib.import_module()` and suppresses only the exact missing optional module; unrelated missing dependencies still raise.
- Focused isolated-package test passed with the optional module both absent and present.
- Code commit: `79b083843a32ac6837c5ef5e4f38260bbd9301a9`.
- Pending local check: pull/restart ComfyUI and confirm the node appears. This startup fix does not establish real Sulphur 2 conditioning compatibility.


### 2026-12-16 — ComfyUI connector model discovery bug found
- The ComfyUI node queried `folder_paths.get_folder_paths("text_encoders")` while looking for a root named `clip`. The aggregate projection is stored in `models/clip`, so the normal ComfyUI folder registry was wrong for this selector and could leave the dropdown empty / make execution fail before conditioning.
- Fixed both connector listing and selected-path resolution to use the `clip` folder registry. Gemma lookup remains `text_encoders`; Sulphur GGUF lookup remains `diffusion_models`.
- The standalone Sulphur 2 conditioning route already has recorded local PASS results for real Gemma capture, aggregate projection, and Sulphur GGUF connector weights. This fix addresses the ComfyUI adapter's asset discovery, not a new conditioning math implementation.
- ComfyUI-side validation is still pending. After pulling, refresh/restart ComfyUI, confirm the projection dropdown lists the aggregate connector file, run the node, and inspect its diagnostics STRING output. No claim of a successful ComfyUI run is made.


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


## 2026-12-16 — Custom Sulphur 2 Sampler node implemented

- Added the exact ComfyUI display name Custom Sulphur 2 Sampler and registered it alongside Sulphur 2 Text Conditioning.
- Inputs: CONDITIONING, video LATENT, audio LATENT, Sulphur 2 GGUF selector, steps, seed, frame rate, and free-VRAM safety margin. Outputs: separate sampled video/audio LATENT dictionaries plus compact diagnostics.
- Extended the reusable paired-stream pipeline to accept externally prepared conditioning and externally supplied ComfyUI video/audio latent tensors. This skips the second Gemma pass and skips VAE decode; the node returns latents to the downstream ComfyUI graph.
- Video noise_mask is transferred and applied at denoising boundaries; the original latent dictionaries and their metadata are retained in the outputs.
- LTXVImgToVideoInplace bypass mode has no image mask and is treated as T2V; active image conditioning carries its noise mask and is treated as I2V. ComfyUI source confirms bypass returns the latent unchanged, while active conditioning writes the encoded image into the latent and sets the noise mask. Source: https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_lt.py
- Code commits: 4d67a89, dc9b6f8, e42884d, 528931b, f0540b2, c30e864.
- Status: implementation pushed; not yet run inside the user's ComfyUI. First local test must confirm node registration and run a small T2V graph, followed by I2V to verify first-frame preservation and noise-mask behavior. Do not mark ComfyUI sampler acceptance complete until both runs pass.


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


## Sampler seed range correction

- The `Custom Sulphur 2 Sampler` seed input now declares the full unsigned 64-bit range (`0` through `0xFFFFFFFFFFFFFFFF`) so ComfyUI's randomize control does not fall back to its small default integer range.
- Default seed is a representative 15-digit value (`874085480483534`); ComfyUI can still randomize it after generation.
- Local ComfyUI UI behavior must be verified after pulling this change.


## Scalerack image resize-and-crop node

Added a separate ComfyUI node named **Scalerack Image Resize & Crop**. It uses Scalerack Magic Kernel Sharp to resize an image to cover the requested dimensions without stretching, then center-crops to the exact target width and height. It accepts batched IMAGE tensors with RGB or RGBA channels. The node is registered independently of the Sulphur 2 sampler.

Dependency: `scalerack>=0.3.1` in `requirements.txt`. Local ComfyUI registration and image-output validation remain pending.


### Sampler console progress and ETA

- The Custom Sulphur 2 Sampler now mirrors each completed transformer block-step pair to ComfyUI's console as one compact JSON line.
- Each line reports completed/total pairs, percentage, current step, last completed block, elapsed seconds, and ETA seconds.
- ETA is estimated from the average duration of completed block pairs after the first pair, excluding model-loading/setup time before sampling. The first progress line reports a null ETA because there is not yet a measured block duration.
- Console output is written to the original stdout so it remains visible while the pipeline captures its internal stderr progress events.
- Code commits: `dd5b8e3`, `81c8383`. Local console output and ETA behavior require confirmation during a ComfyUI run.


### 2026-12-16 — Sampler progress uses ComfyUI logging

- Replaced the direct `sys.__stdout__` write with `logging.getLogger(__name__).info(...)` in `conditioning/sampler_node.py`.
- Progress JSON records now go through Python's configured logging handlers and propagate to ComfyUI's root logging configuration, instead of bypassing it to the launching terminal (such as PyCharm).
- This is a source-level change. Verify on the next local run that records appear in the ComfyUI console; no local runtime is available in this editing session.

### 2026-12-16 — ComfyUI I2V sampling parity

- The first-frame mask polarity was rechecked against upstream `LTXVImgToVideoInplace`: mask `0` preserves the encoded reference latent and mask `1` permits denoising. The existing mask blend polarity was already correct; do not invert it.
- The official Sulphur 2 distilled I2V workflow uses ComfyUI's shifted `LTXVScheduler` (`max_shift=4`, `base_shift=1.5`, stretch enabled, terminal `0.1`) and `euler_ancestral_cfg_pp`. The custom ComfyUI I2V path previously used the older fixed `BASE_SIGMAS` schedule and deterministic Euler updates instead.
- Updated masked I2V to use the native token-shifted LTX sigma schedule. Retained deterministic Euler integration because this custom conditioning interface supplies only positive conditioning; CFG++ requires a real unconditional model pass and must not be approximated with a plain ancestral update. The fixed-noise reference trajectory is still restored after each step, so the masked source frame reaches its exact clean latent at sigma zero.
- The existing T2V and standalone pipeline schedule/update paths are unchanged. One-step scheduling has a finite fallback because the upstream stretch formula degenerates with only one non-zero sigma.
- Source-level formula checks passed for 1, 2, 3, 4, and 8 steps. No local Windows/ComfyUI generation was run here; user I2V acceptance is still pending.


## 2026-12-16 — ComfyUI sampler generation acceptance

User-run ComfyUI generation tests passed after the I2V sampling correction:
- I2V: perfect visual result; accepted by the user.
- I2V with reference audio: passed; audio reference works with I2V.
- T2V: perfect result in the follow-up regression test.

This confirms both ComfyUI generation modes on the user's machine. The I2V result also confirms that the current masked I2V path in `pipelines/t2v_pipeline.py` works with the supplied video latents from `LTXVImgToVideoInplace` and the reference-audio path. Keep the current shared ComfyUI pipeline architecture; do not route I2V to standalone `i2v_core.py` unless a future regression justifies that change. The standalone reference branch remains untouched.
## 2026-12-16 — One-time working-set trim before ComfyUI sampling

- Added a single best-effort Python garbage collection and Windows `psapi.EmptyWorkingSet` call at the beginning of `CustomSulphur2Sampler.sample`, after upstream conditioning has completed and before sampler setup/block execution.
- The trim is performed once per sampler invocation; the existing every-7-block trim behaviour inside the streamed transformer path is unchanged.
- The operation does not unload ComfyUI's audio/video VAEs, clear CUDA cache, alter latents/conditioning, or change transformer execution. It only asks Windows to trim reclaimable pages from the ComfyUI process working set.
- The sampler continues if the Windows trim API is unavailable or fails; its result is included in final diagnostics as `working_set_trim_before_sampling`.
- Source-level change only. Validate on Windows by comparing RAM immediately before sampler start and during the first blocks; no local ComfyUI runtime test was run here.


## 2026-12-16 — Standalone I2V preprocessing test corrected

The first test version incorrectly imported `image_nodes.scalerack_resize`, a ComfyUI custom-node module that is not part of the standalone runtime. That dependency was removed.

The test now reproduces the Scalerack IMAGE-node's ndarray resize/center-crop operations locally, without importing ComfyUI or any custom-node package, and compares that result against the standalone PIL preprocessing path. This checks the two Scalerack input modes and crop behavior using the same source image. It remains CPU-only and does not load model weights or write files.

The corrected test has been pushed but has not yet been run locally. Do not treat preprocessing parity as passed until the user runs it.


### Standalone test project-root import fix

The user's next run exposed that executing a script under `temp_tests/` places that directory, not the repository root, on `sys.path`. Updated the test to derive the repository root from `__file__` and prepend it before importing `pipelines.runtime`. This keeps imports self-contained and independent of the current working directory. Code commit: `1aba054938d55b49fac8144124225328b116bcc6`. Test still pending.


### Standalone no-reference I2V parity — 2026-12-16

- [x] Image preprocessing parity passed: source 1344×768, target 544×256, resized 544×311; output `[1,256,544,3]`; max absolute difference 0.00196087 (tolerance 0.00392257).
- [x] Video-latent construction parity passed: exact samples and noise-mask equality against local `LTXVImgToVideoInplace` semantics; samples `[1,128,13,8,17]`, mask `[1,1,13,1,1]`, mask values `[0.0,1.0]`, strength 1.0.
- Both tests: CPU-only, no ComfyUI imports, no model loads, no CUDA, no file writes. Video test uses synthetic encoded latent; it does not test VAE encoding or generation.
- [ ] Validate `LTXVEmptyLatentAudio` construction and combined no-reference I2V inputs. Reference-audio remains Phase 2.

- Test launch initially failed because `inspect_t2v_latent_geometry.py` used a package-relative import while loaded as a top-level module by the test. Fixed it to import `management.settings` absolutely; repository root is already inserted into `sys.path`. Code commit: `0cc07f3b03d628b1c78ffa7871bec17c8fd4edb6`. Re-run the empty-audio parity test; result pending.


### Standalone no-reference I2V — empty audio latent parity PASS (2026-12-16)

User-run result: `i2v_empty_audio_latent_parity` PASS. For 97 frames at 24 FPS, standalone geometry and empty-audio construction both produce `[1, 8, 101, 16]`. The latent is finite, zero-filled, CPU `float32`; no ComfyUI imports, CUDA, VAE weight loading, or file writes. This validates empty latent construction and geometry only, not sampler noise or generation.

The three isolated no-reference I2V input checks now pass: image preprocessing parity, video latent insertion/mask parity, and empty audio latent geometry/zero initialization. Next: combine these into a single no-reference I2V input-contract validation, still without invoking the sampler. Reference WAV/audio-mask support remains Phase 2.

Configuration check: `management/settings.py` already points `LTX_GGUF` to `MODEL_ROOT / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"`, which resolves to the required local Sulphur 2 file. No settings change was needed.


### Combined no-reference I2V input-contract test added (2026-12-16)

Added `temp_tests/test_i2v_no_ref_input_contract.py` (commit `f1e563d7996844fa5a910154ae72447408529f0f`). It combines the three previously passing CPU-only checks: Scalerack image preprocessing parity, video latent insertion/noise-mask parity, and empty-audio latent geometry/zero initialization. It reads VAE checkpoint metadata only; it does not load VAE weights, invoke the sampler, use CUDA, import ComfyUI, or write files.

Run one command:

```bat
python temp_tests\\test_i2v_no_ref_input_contract.py "D:\\path\\to\\the\\same\\reference-image.png"
```

Use the same image used for the earlier preprocessing parity test. Await the compact JSON result before proceeding to full no-reference I2V generation.


### Scope correction — no-start-frame path first (2026-12-16)

The earlier combined test version was incorrect for the current phase: it required a start image and included image preprocessing plus synthetic image-latent insertion. Do not run or use that earlier version. Commit `7fe7e6233e3288d8430191c0fedb5734ebd854e3` replaces it with a no-start-frame contract test; it takes no image argument and checks only video/audio latent geometry and zero-filled empty inputs. It does not claim parity with the image-conditioned `LTXVImgToVideoInplace` node, does not create reference-image latents, and does not invoke the sampler.

The earlier image preprocessing and video-latent parity passes remain valid for their narrow image-conditioned scope, but are deferred from the current no-start-frame path. Revisit those tests when start-frame I2V is addressed. Reference audio remains deferred too.

Run:

```bat
python temp_tests\\test_i2v_no_ref_input_contract.py
```

This is a geometry/empty-input check, not a full T2V generation or Comfy node parity test.


### User result — previous image-conditioned combined test PASS (2026-12-16)

The reported command included a start-image path and returned test=i2v_no_ref_input_contract with image crop/resize metrics, video samples/mask parity, and empty audio shape. It passed those checks: image output [1,256,544,3], resized 544x311, max difference 0.00196087; video latent [1,128,13,8,17], mask [1,1,13,1,1], samples and mask equal; audio latent [1,8,101,16], zero-filled. No ComfyUI imports, CUDA, VAE weights, sampler, or file writes.

Important: this output is from the earlier image-conditioned version of the combined test, not the corrected no-start-frame version. It therefore does not validate the no-start-frame input path. The corrected file is commit 7fe7e6233e3288d8430191c0fedb5734ebd854e3; after pulling that commit, run it with no positional image argument. Its output test name is no_start_frame_empty_av_latent_contract and includes start_image_used:false.


### Corrected no-start-frame / no-reference-audio input contract — PASS (2026-12-16)

User ran the corrected test without an image argument. Result: status=ok, test=no_start_frame_empty_av_latent_contract; start_image_used=false; reference_audio_used=false; sampler_invoked=false; video latent [1,128,13,8,17] float32 zero-filled; audio latent [1,8,101,16] float32 zero-filled; 97 frames at 24 FPS. No ComfyUI imports, CUDA, VAE weights, or file writes. This validates geometry and empty-input construction only; it does not validate actual sampler noise behavior or full T2V generation.


### No-start-frame runtime trace

Inspected `pipelines/t2v_pipeline.py` latent initialization. With neither external video nor audio latents supplied, the pipeline derives both shapes from VAE checkpoint metadata, then seeds RNG with `args.seed` and creates video and audio noise using `torch.randn` / `torch.randn` respectively. The video mask is initialized to all ones. It does not use zero-filled latent tensors as sampler inputs in this branch. The passing no-start-frame contract test verifies geometry/empty input construction only; it does not yet exercise this actual seeded-noise initialization or sampler handoff.


### Actual no-start T2V noise initializer test added

Extracted the existing no-start initialization into `pipelines/runtime/t2v_latent_init.py` and wired `pipelines/t2v_pipeline.py` to call it. It preserves the existing RNG behavior: `torch.manual_seed(seed)`, then `torch.randn(video_shape)`, then `torch.randn(audio_shape)`, then an all-ones video mask shaped `(1,1,*video_shape[2:])`. New CPU-only test: `temp_tests/test_no_start_t2v_noise_init.py`. It checks exact runtime helper behavior, expected video/audio shapes, mask shape/values, nonzero finite noise, and seed reproducibility. No model loading, CUDA, ComfyUI, sampler execution, or file writes. Awaiting user run.


### Actual no-start T2V seeded noise initialization — PASS (2026-12-16)

User ran `temp_tests/test_no_start_t2v_noise_init.py`: status `ok`; video `[1,128,13,8,17]`, audio `[1,8,101,16]`, mask `[1,1,13,8,17]`; mask all ones; seeded outputs reproducible; both noise tensors finite/nonzero; CPU float32. No CUDA, ComfyUI imports, model loads, or file writes. This validates the exact extracted runtime initializer only, not projection or transformer/sampler execution.


### No-start T2V real patchify projection test added

Added `temp_tests/test_no_start_t2v_real_projection.py`. It uses the exact shared no-start noise initializer, 97-frame 544×256 VAE-derived geometry, actual GGUF patchify projection weights, production `project()` implementation, and production latent-to-token reshape order. It checks video/audio token counts, hidden widths (4096/2048), finite outputs, and all-ones video mask. Uses CUDA FP16 to match the runtime projection path; does not load transformer blocks or invoke the sampler. No ComfyUI imports or output files. Awaiting user run.


### Projection test import fix

User's first run exposed package-relative imports (`...management` and `.inspect_t2v_latent_geometry`) in `pipelines/runtime/transformer_input_projection.py`, which fail when the test imports the module from the repository root. Replaced them with standalone absolute imports from `management.settings` and `pipelines.runtime.inspect_t2v_latent_geometry`. No projection logic changed. Awaiting rerun.


### No-start T2V real GGUF patchify projection — PASS on GTX 1650 (2026-12-16)

User ran `temp_tests/test_no_start_t2v_real_projection.py`: status `ok`, test `no_start_t2v_real_patchify_projection`.

At 97 frames, 24 FPS, 544×256:
- Video latent [1,128,13,8,17] → tokens [1,1768,128] → projected hidden [1,1768,4096].
- Audio latent [1,8,101,16] → tokens [1,101,128] → projected hidden [1,101,2048].
- Actual Sulphur GGUF patchify weights; FP16 CUDA; both projected outputs finite; video mask all ones.
- GTX 1650 peak CUDA allocation: 61,575,680 bytes (~58.7 MiB).
- No transformer blocks loaded, sampler not invoked, no ComfyUI imports, no file writes.

This validates seeded no-start AV noise → production token reshape → real patchify projection. It does not validate transformer-block input preparation, block execution, or sampler denoising.

Next: isolate the exact first transformer-block input preparation/handoff using the real projected video/audio hidden states and real conditioning/AdaLN inputs, but do not execute all 48 blocks or start full generation. Keep the test bounded for the 4 GB GTX 1650 and preserve no-start/no-reference-audio scope.


### First transformer-block input boundary test added (2026-12-16)

Added `temp_tests/test_no_start_t2v_first_block_input_boundary.py`. It uses the 97-frame 544×256 no-start geometry, actual seeded noise initializer, real GGUF patchify projections, all eight real GGUF AdaLN paths, block-0 learned modulation tables, and production video/audio/cross-stream RoPE builders. It validates finite values and the exact AV/context/AdaLN input shapes expected at the first block boundary.

The 1024-token video/audio conditioning contexts are deterministic synthetic tensors with production-compatible shapes; Gemma conditioning is deliberately not claimed by this test. It does not load transformer block projection weights, invoke a block forward, run the sampler, import ComfyUI, load VAE weights, or write files. Awaiting user run.

Run:
```bat
python temp_tests\\test_no_start_t2v_first_block_input_boundary.py
```


### Standalone import-path correction (2026-12-16)
The first-block boundary test exposed another root-level relative import that cannot resolve when scripts are launched from the repository root: `pipelines/runtime/adaln_timestep.py` imported `...management.settings`. Changed it to `management.settings`. Also corrected the equivalent `..management.settings` import in `pipelines/t2v_pipeline.py`, which the boundary test imports for production AdaLN helpers. Audited the other modules imported by this test; their remaining relative imports are package-local (for example `.runtime` / `.video_attn1`) and valid. No model or sampler logic changed.


### No-start first transformer-block input boundary — PASS on GTX 1650 (2026-12-16)

User ran `temp_tests/test_no_start_t2v_first_block_input_boundary.py`: status `ok`.
- 97 frames @24 FPS, 544×256; 1,768 video tokens and 101 audio tokens.
- Real GGUF patchify projections and AdaLN; all six block-0 modulation tables verified; production RoPE generated.
- First-block tensors all finite with expected shapes: video [1,1768,4096], audio [1,101,2048], video context [1,1024,4096], audio context [1,1024,2048], video AdaLN [1,1768,9,4096], audio AdaLN [1,101,9,2048], video AV AdaLN [1,1768,16384], audio AV AdaLN [1,1,8192], video prompt AdaLN [1,1,2,4096], audio prompt AdaLN [1,1,2,2048].
- Conditioning context is synthetic shape-valid input, not Gemma output.
- Peak CUDA allocation 589,608,448 bytes (~562.3 MiB).
- No transformer block loaded or executed; no sampler, ComfyUI import, or file writes.
- Next: load only transformer block 0 weights and execute exactly one real paired video/audio block forward with these synthetic contexts. Do not run the 48-block stack or full sampler.


### Single real paired transformer block test prepared (2026-12-16)
Extended `temp_tests/test_no_start_t2v_first_block_input_boundary.py` to execute exactly block 0 through production `sequential_paired_stream.execute_block`, after constructing and validating the same real-GGUF patchify/AdaLN inputs and production RoPE. It loads real block-0 GGUF attention/FFN/modulation weights and runs the paired video/audio forward. Conditioning contexts remain synthetic shape-valid tensors (not Gemma output). No sampler or additional transformer blocks are executed. A 1 GB free-VRAM safety reserve is enforced before block execution. Awaiting GTX 1650 run.


### No-start T2V single real paired transformer block — PASS on GTX 1650 (2026-12-16)

User ran the updated `temp_tests/test_no_start_t2v_first_block_input_boundary.py`: status `ok`, test `no_start_t2v_single_real_paired_block`.
- Executed exactly paired transformer block 0 using real GGUF block weights, real patchify/AdaLN inputs, six block-0 tables, and production RoPE.
- Video output [1,1768,4096], audio output [1,101,2048]; both finite.
- Text-conditioning contexts remain synthetic shape-valid tensors, not Gemma output.
- Maximum staged matrix 134,217,728 bytes (128 MiB); peak CUDA allocation 543,213,056 bytes (~518 MiB).
- No sampler, no other transformer blocks, no ComfyUI imports, and no file writes.

Next bounded validation: execute two sequential real paired blocks (0 then 1), feeding block-0 outputs into block 1. Keep synthetic conditioning explicit; do not run the full stack or sampler.


### Two sequential real paired blocks test prepared (2026-12-16)

Added `temp_tests/test_no_start_t2v_two_real_paired_blocks.py`. It reuses the real no-start noise → GGUF patchify → AdaLN/RoPE preparation, then executes production `execute_block` for blocks 0 and 1 sequentially, feeding each block's video/audio outputs into the next. Both blocks use real GGUF weights; conditioning contexts remain synthetic shape-valid tensors, not Gemma output. Each block has the 1 GiB free-VRAM safety reserve. Checks output shapes and finiteness after each block and reports per-block staged-matrix bytes and peak CUDA allocation. No sampler, full stack, ComfyUI, or file writes. Awaiting GTX 1650 run.

Run:
```bat
python temp_tests\\test_no_start_t2v_two_real_paired_blocks.py
```


### No-start T2V two sequential real paired blocks — PASS on GTX 1650 (2026-12-16)

User ran `temp_tests/test_no_start_t2v_two_real_paired_blocks.py`: status `ok`.
- Blocks 0 then 1 executed sequentially with real GGUF weights; block-0 AV outputs were passed into block 1.
- Final video [1,1768,4096] and audio [1,101,2048] outputs were finite.
- Each block's largest staged matrix: 134,217,728 bytes (128 MiB); peak CUDA allocation: 558,110,208 bytes (~532 MiB).
- Conditioning contexts remain synthetic shape-valid tensors, not Gemma output.
- No sampler, ComfyUI imports, or file writes.

Next: validate four sequential paired blocks (0–3), checking finite AV outputs after each block and retaining the 1 GiB free-VRAM safety reserve. Still no sampler or full-stack execution.


### Four-block sequential test prepared (2026-12-16)
Added `temp_tests/test_no_start_t2v_four_real_paired_blocks.py`. It executes production paired blocks 0, 1, 2, and 3 sequentially, passing each AV output to the next; checks output shapes and finiteness after every block. Real GGUF weights, synthetic shape-valid contexts, 1 GiB free-VRAM safety reserve per block. No sampler, full stack, ComfyUI, or file writes. Awaiting GTX 1650 run.


### 2026-12-16 — Four sequential real paired T2V blocks PASS; preserve 7-block working-set trim

- User result: `no_start_t2v_four_sequential_real_paired_blocks`, status `ok`, 97 frames @24 FPS, 544×256; blocks 0, 1, 2, 3 executed sequentially with each AV output passed to the next block.
- Real GGUF patchify/AdaLN/block weights and production RoPE. Video output [1,1768,4096], audio output [1,101,2048], both finite. Conditioning contexts remain synthetic shape-valid fixtures, not Gemma output.
- Each block's maximum staged matrix was 134,217,728 bytes (128 MiB); peak CUDA allocation was 558,110,208 bytes (~532 MiB).
- No sampler, ComfyUI imports, or file writes.
- **Mandatory memory rule:** retain Windows process working-set trimming via `trim_working_set` every 7 transformer blocks. This is beneficial working-set management, not CUDA cache cleanup; do not remove it or replace it with `empty_cache()`. The next multi-block test must preserve this cadence. The four-block test does not reach the first trim boundary.
- Next bounded validation: execute blocks 0–7 sequentially with the working-set trim after block 7; report that the trim was actually invoked and whether execution continues with finite outputs.


### 2026-12-16 — Eight-block sequential T2V test prepared; trim boundary included

- Added `temp_tests/test_no_start_t2v_eight_real_paired_blocks.py` (commit `2c80610b719db0c86cb409da72e445d469d43a03`).
- Executes real paired blocks 0–7 sequentially, passing each AV output forward; uses real GGUF weights, actual no-start noise/projection/AdaLN/RoPE, and synthetic shape-valid contexts (not Gemma output).
- Performs GC/CUDA cache cleanup at block boundaries and explicitly invokes production Windows `trim_working_set()` immediately after the seventh completed block. On Windows, a missing trim invocation fails the test. Reports trim result, per-block staged matrix bytes, and peak CUDA allocation.
- 1 GiB free-VRAM safety reserve per block. No sampler, ComfyUI imports, or file writes. Awaiting user run.


### 2026-12-16 — Eight sequential real paired T2V blocks PASS; console progress required

- User result: `no_start_t2v_eight_sequential_real_paired_blocks`, status `ok`; blocks 0–7 completed sequentially, finite video [1,1768,4096] and audio [1,101,2048].
- Windows working-set trim after block 7 was confirmed: `working_set_trim_after_block_7=true`. Keep `trim_working_set()` every 7 completed transformer blocks; this is separate from CUDA cache cleanup.
- Each block maximum staged matrix 134,217,728 bytes; peak CUDA allocation 558,110,208 bytes. Synthetic shape-valid contexts, not Gemma output; no sampler, ComfyUI imports, or file writes.
- New invariant: every long-running test must print compact, flushed console progress during execution, including current stage and block X/N, completion, and working-set trim events. Do not leave users waiting for only a final JSON result.
- Updated the 8-block test to emit live progress (commit `7d93d44caa3706411ad5b05cdc8655c5f4f3c1c4`). Added 16-block sequential test with progress and trim checkpoints after blocks 7 and 14 (commit `371007e0b303491a243b5a30207b6b2e67a9abd6`). Awaiting run.


### 2026-12-16 — Sixteen sequential real paired T2V blocks PASS; reusable pipeline direction

- User confirmed `no_start_t2v_sixteen_sequential_real_paired_blocks` PASS on GTX 1650: all blocks 0–15 executed sequentially; every video/audio output remained finite with expected shapes.
- Real GGUF patchify/AdaLN/block weights and production RoPE; conditioning contexts remain synthetic shape-valid tensors, not Gemma output. Sampler was not invoked; no ComfyUI imports or file writes.
- Maximum staged matrix was 134,217,728 bytes (128 MiB) for every block; peak CUDA allocation remained 558,110,208 bytes (~532 MiB).
- Windows `trim_working_set()` was invoked successfully after completed blocks 7 and 14 (`working_set_trim_events`: after_block 6 and 13).
- Reusable-pipeline requirement: expose the working-set trim cadence as a caller-configurable option, preferably `working_set_trim_interval` on `T2VPipelineConfig` with a per-call override. Default 7; validate positive integer; interval 0 must not silently disable mandatory trimming in the low-VRAM preset. Pipeline owns the cadence, invokes the production Windows trim at each boundary, and emits progress/telemetry for each event. Keep OS working-set trim distinct from `torch.cuda.empty_cache()`.
- Added `temp_tests/test_no_start_t2v_forty_eight_real_paired_blocks.py` (commit `4e8775e4415e4dedef5cb76e589e389f41ea6401`) to execute all 48 paired blocks sequentially, with flushed block X/48 progress and trim checkpoints after every 7 completed blocks. Awaiting GTX 1650 run. Conditioning remains synthetic; no sampler.


### 2026-12-16 — Full 48-block sequential real paired T2V PASS; reusable trim API implemented

- User confirmed `no_start_t2v_48_sequential_real_paired_blocks` PASS: blocks 0–47 executed sequentially with real GGUF paired AV block weights, real patchify/AdaLN and production RoPE. Video `[1,1768,4096]` and audio `[1,101,2048]` outputs remained finite.
- All 48 blocks reported a maximum staged matrix of 134,217,728 bytes (128 MiB); peak CUDA allocation remained 558,110,208 bytes (~532 MiB).
- Production Windows `trim_working_set()` succeeded after completed blocks 7, 14, 21, 28, 35, and 42. No sampler, ComfyUI imports, or file writes. Contexts remain synthetic shape-valid fixtures, not Gemma conditioning.
- Implemented reusable setting in `pipelines/t2v_pipeline.py` (commit `273e6a986db45cc4969ecba1e93222bfc3261691`, helper refinement `5f07b1ca7fffb094db7b5c12afc26fe38aa7065c`, compatibility/comment refinement `7f9b2d9230ef92c6bf5fc72ea812d7cfe3289e59`): `T2VPipelineConfig.working_set_trim_interval` defaults to 7; `T2VPipeline.__call__(..., working_set_trim_interval=...)` supports a per-call override. Positive integers only; 0/negative/bool/non-integer values rejected. Effective cadence is counted across completed transformer block executions, including across sampler steps. Each trim emits a flushed `working_set_trim` event to progress callbacks and is included in result metadata. Windows trim remains distinct from CUDA cache cleanup.
- Added CPU-only API contract test `temp_tests/test_t2v_working_set_trim_api.py` (commit `e3e5ecb934e860bc9e71921d7f36366834cd1cd6`); awaiting user run. Next test command: `python temp_tests\\test_t2v_working_set_trim_api.py`.


### 2026-12-16 — Reusable T2V working-set trim API contract PASS

- User ran `temp_tests/test_t2v_working_set_trim_api.py`: status `ok`; default interval 7, config override 3, constructor override 5; 10 invalid constructor/per-call interval values rejected; no CUDA required.
- This confirms the reusable `T2VPipelineConfig.working_set_trim_interval` and per-call override validation contract. Full runtime cadence was already exercised by the 48-block test, which confirmed six successful production Windows trims.
- Next bounded milestone: replace synthetic transformer context fixtures with actual Gemma-generated conditioning context in a standalone test, then feed it through the real 48-block paired stack and sampler. Keep no-start/no-reference-audio scope; do not add I2V or reference audio here.


### 2026-12-16 — Reusable trim API test PASS; real Gemma conditioning test added

- User result `t2v_working_set_trim_api`: status `ok`; default 7, config override 3, constructor override 5; 10 invalid values rejected; CPU-only.
- Added `use_cache=False` support to `run_conditioning_isolated()` so a conditioning validation can prove it executed the real Gemma GGUF + connector path rather than loading cached embeddings (commit `6b3d9fd400c748be94cddec866cd8cbc43e71ee4`).
- Added `temp_tests/test_no_start_t2v_real_gemma_conditioning.py` (commit `bfcfa95473d15500e8e556de3d68ec0099ff078a`). It runs the real conditioning worker in an isolated process, validates finite CPU float32 `[1,1024,6144]`, boolean all-valid mask `[1,1024]`, split video `[1,1024,4096]` and audio `[1,1024,2048]` contexts, and verifies `llama_cpp` did not leak into the parent. No transformer blocks, sampler, or output files. Awaiting GTX 1650 run.
- Next after pass: integrate real Gemma context into the existing 48-block path, initially one transformer block to isolate context semantics, then expand to full stack and sampler.


### Real Gemma conditioning validation — PASS
- Test: `no_start_t2v_real_gemma_conditioning`.
- Conditioning generated from the real Gemma GGUF and connector; cache bypassed.
- Combined context `[1,1024,6144]` float32; video context `[1,1024,4096]`; audio context `[1,1024,2048]`; mask `[1,1024]`, all valid; context finite.
- Conditioning ran in a CUDA child process which exited cleanly; `llama_cpp` absent from parent process.
- Zero transformer blocks and no sampler; no files written.
- Result: PASS. Next integration boundary is feeding this real conditioning into the production 48-block paired transformer path.


### Real Gemma + full sampler integration test prepared
- Added `temp_tests/test_no_start_t2v_real_gemma_full_sampler.py`.
- Uses pipeline-owned isolated real Gemma GGUF + connector conditioning (cache behavior follows production default), then executes all 48 real paired transformer blocks and one denoising step.
- Uses no-start seeded video/audio noise; no start image or reference audio.
- Checks child-process lifecycle, no `llama_cpp` leakage, finite latent updates for both modalities, output latent geometry, and the default 7-block working-set trim cadence.
- VAE decode is disabled; no media or latent files are written. Awaiting local GTX 1650 run.


### Real Gemma + complete 48-block sampler integration — PASS
- User ran `no_start_t2v_real_gemma_full_sampler`: status `ok`.
- Pipeline-owned real Gemma GGUF + connector conditioning; combined context `[1,1024,6144]`; isolated child exited before transformer; `llama_cpp` absent in transformer process.
- All 48 real paired transformer blocks executed in one sampler step (48 block-step pairs); sampler finite and both modalities updated.
- Final finite latent shapes: video `[1,128,13,8,17]`; audio `[1,8,101,16]`.
- Working-set trim interval 7; all six events invoked successfully after completed blocks 7, 14, 21, 28, 35, 42.
- Peak CUDA allocation 542,465,536 bytes; elapsed 317.245 seconds.
- VAE decode disabled; no files written. This validates the real no-start T2V conditioning-to-sampler path. Next: validate VAE decode/output separately, retaining the same no-start/no-reference-audio scope.


### Real Gemma full T2V + VAE decode test prepared
- Added `temp_tests/test_no_start_t2v_real_gemma_vae_decode.py`.
- Runs pipeline-owned real Gemma conditioning, all 48 paired transformer blocks, one sampler step, then standalone video and audio VAE decode.
- Validates video output `[1,97,256,544,3]`, stereo audio output shape/sample rate, finite decoded tensors, and no media/latent file output.
- Preflights transformer, Gemma, connector, video VAE, and audio VAE assets. Emits stage/block/trim progress.
- Awaiting GTX 1650 run. No start image or reference audio.


## No-start T2V: real Gemma + full sampler + VAE decode PASS (2026-12-16)

`temp_tests/test_no_start_t2v_real_gemma_vae_decode.py` passed. Pipeline-owned real Gemma GGUF + connector conditioning; all 48 paired transformer blocks; one sampler step; standalone video and audio VAE decode completed in memory. Video output `[1,97,256,544,3]` and audio output `[1,2,192480]` at 48 kHz; both finite. Peak CUDA 542,465,536 bytes; elapsed 291.051 s. No media or latent files written. This closes the complete no-start T2V generation-and-decode validation; output encoding/muxing is not tested by this run.


## No-start T2V MP4 mux integration test prepared (2026-12-16)

Added `temp_tests/test_no_start_t2v_real_gemma_mux.py`. This is the next runtime gate after the real Gemma + 48-block + sampler + standalone VAE in-memory decode PASS. It repeats the 544×256, 97-frame @24 FPS, one-step no-start T2V run, requests `outputs/no_start_t2v_mux_test.mp4`, exercises H.264 video encoding and AAC audio muxing, then asks FFmpeg to decode both output streams. It checks 97 video frames, 544×256, 24 FPS, stereo 48 kHz audio with 192,480 decoded samples, both stream flags, output size/path, and absence of returned latent/decoded tensor artifacts. The test has been committed; local execution/result is pending.


## No-start T2V MP4 mux PASS (2026-12-16)

User ran `temp_tests/test_no_start_t2v_real_gemma_mux.py`: status `ok`. Pipeline-owned real Gemma GGUF + connector; 48 transformer blocks; one sampler step; both standalone VAEs decoded successfully. Production H.264/AAC mux produced `C:\\Users\\User\\Desktop\\tests\\lite_video\\outputs\\no_start_t2v_mux_test.mp4` (2,580,835 bytes). Verified 97 frames at 544×256 / 24 FPS and stereo 48 kHz audio with 192,480 samples; both streams decoded successfully from the final MP4. Peak CUDA 542,465,536 bytes; elapsed 285.69 s; no latent file written. The complete no-start T2V generation, decode, encode, mux, and output-stream verification path now passes.


## Real-image I2V integration test prepared (2026-12-16)

Added `temp_tests/test_i2v_real_gemma_mux.py` (commit `e3988bda50304b49ebe37be5c476c3be1cac7f5e`). Uses the user-supplied `C:\\Users\\User\\PycharmProjects\\WAN_VIDEO\\frames\\Testing\\start_frame.png` and prompt: `the woman looks at the camera and says 'Well, sure looks like it works' and she giggles.` Reference audio is disabled. Runs 544×256, 97 frames at 24 FPS, 4 sampler steps, real Gemma GGUF + connector, 48 paired AV transformer blocks, standalone video/audio VAE decode, and production H.264/AAC MP4 mux to `outputs/i2v_start_frame_test.mp4`. Checks first latent is pinned exactly after every sampler step, video/audio streams exist and both decode, and no latent files are written. Includes flushed stage/block progress and working-set trim checkpoints. Awaiting user execution result.


### I2V standalone import correction (2026-12-16)

The first user run of `temp_tests/test_i2v_real_gemma_mux.py` stopped at import time: `pipelines/i2v_pipeline.py` used `from ..management.settings`, which attempts to traverse above the top-level package when launched from the repository root. Changed it to `from management.settings`, matching the working root-launched T2V pipeline. Fix commit: `d575ed71316c79e4e07201d455c5f37025291d9e`. The I2V integration test has not yet run past import; rerun it to validate the pipeline.


## I2V configurable working-set trim API added (2026-12-16)

Added working_set_trim_interval: int = 7 to I2VPipelineConfig, with config/constructor and per-call overrides. Values must be positive integers. The I2V runtime counts completed transformer block executions across sampler steps, calls the production Windows trim_working_set() at the configured cadence, emits flushed working_set_trim progress events, and reports interval/events/support in result metadata. OS working-set trimming remains distinct from CUDA cache cleanup. Added CPU-only contract test temp_tests/test_i2v_working_set_trim_api.py; awaiting user result. Default remains 7; generation test step count is unchanged.


## 2026-12-16 — TIA2V reference-audio pipeline implementation

Added the separate public API `pipelines/tia2v_pipeline.py` and isolated runtime `pipelines/runtime/tia2v_core.py`. Existing T2V and I2V source files were not modified.

- Supports text + reference WAV, with an optional first-frame image.
- Reference WAV is encoded by the standalone Audio VAE before Gemma/transformer execution. The WAV's measured duration determines the default causal video frame geometry (nearest valid `9 + 8k` frame count at the selected FPS); frame count is not hard-coded to 97.
- The reference audio latent uses an all-zero denoise mask: transformer input is reference latent + fixed noise scaled by sigma; audio timestep/AdaLN uses zero; after each sampler step the reference latent plus the same fixed noise at the next sigma is restored. At sigma zero the final latent must be bit-exact to the encoded reference.
- The model's predicted audio lane is diagnostic only. The final MP4 muxes the user's original WAV, not a generated audio prediction or an audio-VAE re-encode.
- Optional image uses the existing first-latent pinning behavior. Without an image, all video tokens are denoised.
- Exposes `working_set_trim_interval` (default 7), validates positive integers, emits existing flushed stage/block/trim progress, and preserves Windows working-set trimming separately from CUDA cache cleanup.
- No ComfyUI imports and no intermediate latent files.
- Added CPU-only API contract test: `python temp_tests\\test_tia2v_pipeline_contract.py`.
- Implementation commits: `027af378bf98c3ea02a010ab3f26155254dc3c1c`, `efaf2655d40c1840302a6da30bd7911d09a44819`, `52a2fe8b994025cbde75073cf7b2f8238d1e743b`, `de5f93818ca950c1f8aba8f4a78d3a867932315b`, `89fd48de31c93d3cfbadc912331013c4da1a58a1`, `10230e9faeb88ebd7f1551ed387727f0a329e473`.
- Status: implementation committed; CPU API test and first full real-Gemma/48-block audio-reference mux test are pending. Do not treat the runtime as validated until those tests pass.


Integration harness added: `temp_tests/test_tia2v_real_gemma_mux.py`. It uses the previously supplied `start_frame.png`, `output.wav`, prompt “The woman speaks with basic hand gestures.”, 544×256, 24 FPS, and 2 steps (the prior successful audio-reference setting). It checks full 48-block execution, working-set trims, reference-latent restoration, original-WAV mux, and FFmpeg decode of both streams. Run only after the CPU contract test passes.


### TIA2V first contract-test failure — indentation fixed

The first local API contract-test run stopped at import time with an `IndentationError` in `pipelines/runtime/tia2v_core.py` around the optional-image pinning check (the check had been accidentally nested beneath the non-finite error branch). Corrected the sampler block so the finite check, optional first-latent pin validation, and no-image video-change check are at the correct sibling indentation levels. Commit: `53187127fd6de73608783352e2a1e5fa8bd8e366`. The contract test has not yet been rerun; do not mark it passed.


### TIA2V CPU API contract test — PASS

User ran `python temp_tests\\test_tia2v_pipeline_contract.py`: `{"status":"ok","test":"tia2v_pipeline_contract","default_trim_interval":7,"config_trim_override":3,"constructor_trim_override":5,"invalid_trim_values_rejected":12,"audio_3_12s_at_24fps_frames":73,"optional_image":true,"cuda_required":false}`. Confirms lazy public exports, optional image argument, 3.12s/24fps frame derivation to 73 frames, trim default/config/constructor overrides, and invalid trim/step rejection without CUDA. Full real-Gemma TIA2V execution remains pending.


### 2026-12-16 — Full real-Gemma TIA2V reference-audio + image MP4 integration — PASS

User-reported result: `tia2v_real_gemma_reference_audio_mux`, status `ok`.

- Image-conditioned TIA2V completed with the 3.12-second reference WAV; duration-derived video output: 73 frames, 544×256 at 24 FPS (3.0417 s), 2 sampler steps.
- All 48 transformer blocks executed for each step: 96 block-step pairs. Working-set trim events: 13, matching the configured 7-block cadence across the complete run.
- Reference audio latent remained bit-exact; final mux used the original WAV; FFmpeg decoded both MP4 streams.
- Output: `C:\\Users\\User\\Desktop\\tests\\lite_video\\temp_tests\\outputs\\tia2v_reference_audio_test.mp4` (286,120 bytes).
- No latent file written. Elapsed: 582.73 s.

This validates the full image-conditioned TIA2V path: real Gemma conditioning, 48-block AV sampling, fixed reference-audio preservation, standalone VAE/media output, original-WAV mux, and successful decode. The earlier CPU API contract test also passed. TIA2V is now end-to-end validated for this reference-audio case.
\n\n### Experimental T2V early-step block skipping — harness added, run pending\n\nAdded `temp_tests/test_t2v_early_step_block_skip.py` on `standalone_sulphur2-dev` (commit includes the isolated test harness). Experiment B runs the production T2VPipeline for 3 steps: 40 actual `execute_block` calls in steps 1 and 2, followed by all 48 in step 3. The bypass set is the evenly spaced zero-based indices `[5, 11, 17, 23, 29, 35, 41, 47]`; a bypass returns the incoming video/audio hidden states unchanged. This is intentionally a test-local monkeypatch restored in `finally`; `pipelines/t2v_pipeline.py` is unchanged. The harness uses real Gemma conditioning, the production VAEs and MP4 mux, emits console progress and per-step timings, and validates the final MP4 streams. **Not yet run locally; no quality or speed result is claimed.**\n