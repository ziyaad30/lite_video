# Production application status

Updated: 2026-12-14

## Application boundary

- `app.py` is only the Flask web entry point. It must never import, launch, or depend on anything under `debugging/`.
- Diagnostic scripts remain standalone developer tools and are not production application backends.
- The browser UI is a video studio: the generated video player is the primary output surface; raw diagnostic logs are not shown.
- Prompt, width, height, frame count, FPS, sampler steps, and seed are editable UI inputs. The tested 512×288 / 73-frame / 24-FPS geometry is only an initial editable value, never a production limit.
- Duration is displayed as frame count divided by FPS.
- Sampler step count has no UI maximum; the production sampler must reject non-positive values and validate schedule/model constraints.

## Current state — production engine and Studio connected

- The validated real-input LTX-2.3 paired-stream generation path has been extracted into `engine/` and is invoked as a standalone production process. It has no imports from `debugging/`.
- `app.py` now manages generation jobs, stage/block progress, cancellation, playback, and MP4 download.
- The browser UI exposes only the prompt and width/height fields; it does not expose logs or diagnostic data.
- The pipeline retains the tested sequential conditioning → transformer → video decode → audio decode → MP4 mux lifecycle.

## Current state — local hardware verification pending

The current UI shell and Flask routes are in place, but the reusable production generation pipeline is not yet integrated. The `POST /api/run` route deliberately returns HTTP 503 rather than launching a diagnostic and pretending sampled latents are a finished video.

The preview accepts a generated video URL once the production job API supplies one; video/audio decoding and export are not yet connected to Flask.

## Required next implementation

1. Build the UI-independent production pipeline from the independently validated conditioning, transformer/sampler, and VAE components.
2. Keep the strict sequential residency lifecycle: VAE encode/unload; Gemma condition/unload; transformer sample/unload; video VAE decode/unload; audio VAE decode/unload.
3. Preserve only compact latent/conditioning products between stages. Never retain model weights, readers, checkpoint mappings, or runtime handles across stage boundaries.
4. Derive latent geometry from requested width, height, frame count, and FPS. Validate model/VAE geometry without imposing the reference test geometry as a fixed setting.
5. Decode both modalities, mux/export a playable video with audio, and return its URL plus structured progress to Flask.
6. Report concise stage-level progress and elapsed time. Keep detailed diagnostics in backend logs, not in a browser log window.
7. Enable the Generate button only after the real pipeline is integrated and its end-to-end test produces a playable video.

## Regression rules

- Never add a `DIAGNOSTIC` path or subprocess launch to `app.py`.
- Never show a successful generation state when only latent tensors exist.
- Never hard-code 512×288, 73 frames, 24 FPS, or a fixed sampler step count as application constraints.
- Keep generated video playback central to the interface.
