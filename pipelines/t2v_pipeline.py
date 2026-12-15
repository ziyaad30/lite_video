# STOP: READ TODO.md AND dev_notes.md BEFORE EDITING ANY FILE.
"""Callable LTX-2.3 text-to-video pipeline API.

The implementation reuses the validated low-VRAM runtime primitives while
exposing a normal Python call interface (no CLI or subprocess wrapper).
"""
from __future__ import annotations
import contextlib
import gc
import io
import json
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from gguf import GGUFReader

from management.settings import LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE
from pipelines.runtime.generation import (
    DEFAULT_BLOCKS, _ffmpeg_executable, run_conditioning_isolated,
    parse_blocks, make_sigma_schedule, output_timestep_embedding,
    output_head, decode_latents,
)
from pipelines.runtime.inspect_t2v_latent_geometry import build_geometry, checkpoint_config
from pipelines.runtime.transformer_input_projection import read_config, project
import pipelines.runtime.adaln_timestep as adaln
from pipelines.runtime.adaln_timestep import index_tensors, run_adaln
from pipelines.runtime.ltx_video_rope import make_video_patch_position_grid, video_split_rope_frequencies
from pipelines.runtime.audio_block_prefix import audio_position_bounds, audio_split_rope
from pipelines.runtime.bidirectional_av_cross_attention import temporal_bounds
from pipelines.runtime.sequential_paired_stream import (
    VIDEO_WIDTH, AUDIO_WIDTH, GGUFNameIndex, execute_block, snapshot, finite,
    ram_snapshot, trim_working_set,
)

from pipelines.runtime.session import GPU_EXECUTION_LOCK, PipelineCancelledError

@dataclass
class T2VPipelineConfig:
    transformer: Path = LTX_GGUF
    gemma: Path = GEMMA_GGUF
    connector: Path = CONNECTOR_PROJECTION
    video_vae: Path = VIDEO_VAE
    audio_vae: Path = AUDIO_VAE
    width: int = 544
    height: int = 256
    num_frames: int = 73
    frame_rate: float = 24.0
    num_inference_steps: int = 8
    seed: int = 1234
    gpu_layers: int = 15
    safety_free_mib: int = 512
    blocks: str = DEFAULT_BLOCKS
    output_dir: Path = Path("outputs/generated")
    lora_path: Path | None = None
    lora_scale: float = 1.0

class _ProgressCapture(io.StringIO):
    def __init__(self, callback, cancel_callback=None):
        super().__init__()
        self.callback = callback
        self.cancel_callback = cancel_callback
        self.pending = ""
        self.last_console_percent = None

    def write(self, value):
        self.pending += value
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            try:
                event = json.loads(line)
            except (ValueError, TypeError):
                sys.__stderr__.write(line + "\n")
                sys.__stderr__.flush()
                continue
            if not isinstance(event, dict):
                continue
            if self.callback:
                self.callback(event)
            event_type = event.get("event")
            if event_type in ("progress", "block_progress"):
                try:
                    total = max(1, int(event.get("total_pairs", 1)))
                    completed = min(total, max(0, int(event.get("completed_pairs", 0))))
                    percent = int(round(100 * completed / total))
                    if percent != self.last_console_percent:
                        print(f"[T2V] Sampling: {percent}%", file=sys.__stderr__, flush=True)
                        self.last_console_percent = percent
                except (TypeError, ValueError, OverflowError):
                    pass
            elif event_type == "stage":
                stage = str(event.get("stage", "working")).replace("_", " ").title()
                try:
                    percent = int(round(float(event.get("progress", 0.0)) * 100))
                    print(f"[T2V] {stage}: {percent}%", file=sys.__stderr__, flush=True)
                except (TypeError, ValueError, OverflowError):
                    print(f"[T2V] {stage}", file=sys.__stderr__, flush=True)
            if self.cancel_callback and self.cancel_callback():
                raise PipelineCancelledError("generation_cancelled")
        return len(value)

class T2VPipeline:
    def __init__(self, config: T2VPipelineConfig | None = None, **overrides):
        self.config=replace(config) if config is not None else T2VPipelineConfig()
        for key,value in overrides.items():
            if not hasattr(self.config,key): raise TypeError(f"Unknown pipeline option: {key}")
            setattr(self.config,key,value)

    def __call__(self, prompt: str, *, width=None, height=None, num_frames=None,
                 frame_rate=None, num_inference_steps=None, seed=None,
                 output_path=None, output_type="np", return_dict=True,
                 progress_callback=None, cancel_callback=None,
                 lora_path=None, lora_scale=None, return_latents=False,
                 video_context_latents=None, audio_context_latents=None,
                 video_position_start_index=0, audio_position_start_index=0,
                 audio_latent_count=None, decode_output=True,
                 audio_reference_latents=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt_must_be_non_empty")
        if output_type not in {"np", "pt", "path"}:
            raise ValueError("output_type_must_be_one_of_np_pt_path")
        c=self.config
        values=dict(width=c.width if width is None else width,height=c.height if height is None else height,
                    frames=c.num_frames if num_frames is None else num_frames,
                    fps=c.frame_rate if frame_rate is None else frame_rate,
                    steps=c.num_inference_steps if num_inference_steps is None else num_inference_steps,
                    seed=c.seed if seed is None else seed)
        for key in ("width", "height", "frames", "steps", "seed"):
            value = values[key]
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{key}_must_be_an_integer")
        if values["steps"] <= 0:
            raise ValueError("num_inference_steps_must_be_positive_integer")
        if min(values["width"],values["height"],values["frames"]) <= 0 or values["fps"] <= 0:
            raise ValueError("video_geometry_must_be_positive")
        output = (None if not decode_output else
                  (Path(output_path) if output_path else
                   (Path(c.output_dir) / "t2v.mp4" if output_type == "path" else None)))
        selected_lora = c.lora_path if lora_path is None else lora_path
        selected_lora_scale = c.lora_scale if lora_scale is None else lora_scale
        args=SimpleNamespace(prompt=prompt,gemma=str(c.gemma),projection=str(c.connector),
            gguf=str(c.transformer),gpu_layers=c.gpu_layers,safety_free_mib=c.safety_free_mib,
            seed=values["seed"],width=values["width"],height=values["height"],
            frames=values["frames"],fps=values["fps"],steps=values["steps"],
            blocks=c.blocks,output=str(output) if output is not None else None,video_vae=str(c.video_vae),audio_vae=str(c.audio_vae),
            lora_path=str(selected_lora) if selected_lora else None,lora_scale=float(selected_lora_scale),
            return_latents=bool(return_latents), video_context_latents=video_context_latents,
            audio_context_latents=audio_context_latents,
            video_position_start_index=int(video_position_start_index),
            audio_position_start_index=int(audio_position_start_index),
            audio_latent_count=audio_latent_count, decode_output=bool(decode_output),
            audio_reference_latents=audio_reference_latents)
        capture=_ProgressCapture(progress_callback, cancel_callback)
        with GPU_EXECUTION_LOCK:
            with contextlib.redirect_stderr(capture):
                status, result, video, audio, sample_rate = _execute(args, progress_callback)
        if status != 0 or result.get("status") != "ok":
            if result.get("error_type") == "PipelineCancelledError":
                raise PipelineCancelledError(result.get("error", "generation_cancelled"))
            raise RuntimeError(result.get("error", "T2V generation failed"))
        if output_type == "np" and video is not None:
            video, audio = video.numpy(), audio.numpy()
        elif output_type == "path":
            video = audio = None
        result["video"] = video
        result["audio"] = audio
        result["audio_sample_rate"] = sample_rate
        return result if return_dict else ((str(output), result.get("media")) if output_type == "path" else (video, audio))

def _execute(args, progress_callback=None):
    frames_count, fps = int(args.frames), float(args.fps)
    width, height = int(args.width), int(args.height)
    video_vae_path, audio_vae_path = Path(args.video_vae), Path(args.audio_vae)
    previous_device, previous_dtype = adaln.DEVICE, adaln.DTYPE
    steps = int(args.steps)
    if steps <= 0:
        raise ValueError("steps_must_be_positive")
    if min(frames_count, width, height) <= 0 or fps <= 0:
        raise ValueError("video_geometry_must_be_positive")
    if frames_count < 9 or frames_count > 481 or (frames_count - 9) % 8:
        raise ValueError("frames_must_be_9_plus_8k_between_9_and_481")
    if width % 32 or height % 32:
        raise ValueError("width_and_height_must_be_multiples_of_32")
    started = time.perf_counter()
    reader = None
    block_tensor_index = None
    lora_store = None
    print(json.dumps({"event":"stage","stage":"conditioning","progress":0.00}),file=sys.stderr,flush=True)
    try:
        ffmpeg_path = None
        if args.output is not None:
            ffmpeg_path = _ffmpeg_executable()
            encoder_check = subprocess.run(
                [ffmpeg_path, "-hide_banner", "-encoders"],
                capture_output=True, text=True,
            )
            if encoder_check.returncode != 0 or "libx264" not in encoder_check.stdout:
                raise RuntimeError("ffmpeg_libx264_encoder_unavailable")
        blocks = parse_blocks(args.blocks)
        sigmas = make_sigma_schedule(steps)
        torch.manual_seed(args.seed)
        gc.collect()

        # Stage 1: conditioning subprocess must terminate before transformer
        # reader/model access begins. It returns only CPU tensors.
        context_array, mask_array, conditioning_info = run_conditioning_isolated(
            args.prompt, str(args.gemma), str(args.projection),
            str(args.gguf), args.gpu_layers,
        )
        if context_array.shape != (1, 1024, 6144) or mask_array.shape != (1, 1024):
            raise RuntimeError("cpu_conditioning_boundary_shape_invalid")
        if not np.isfinite(context_array).all() or not bool(mask_array.all()):
            raise RuntimeError("cpu_conditioning_boundary_data_invalid")
        conditioning_process_exited = True
        print(json.dumps({"event":"stage","stage":"sampling","progress":0.00}),file=sys.stderr,flush=True)
        if args.lora_path:
            print(f"[LoRA] Loading adapter: {args.lora_path}", file=sys.stderr, flush=True)
            from pipelines.runtime.lora import LoRAStore
            lora_store = LoRAStore(args.lora_path, args.lora_scale)
            print(f"[LoRA] Loaded {lora_store.module_count} modules; strength={args.lora_scale:g}", file=sys.stderr, flush=True)
        else:
            print("[LoRA] Disabled for this T2V run.", file=sys.stderr, flush=True)

        # Initialize the transformer-stage CUDA context only after the
        # conditioning child (and its llama_cpp/CUDA runtime) has exited.
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float16
        torch.cuda.empty_cache()

        # Stage 2: only now open the transformer GGUF and prepare real inputs.
        reader = GGUFReader(str(args.gguf), "r")
        block_tensor_index = GGUFNameIndex(reader)
        config = read_config(reader)
        if not bool(config.get("cross_attention_adaln", False)):
            raise RuntimeError("checkpoint_cross_attention_adaln_disabled")
        if not bool(config.get("use_prompt_adaln_single", True)):
            raise RuntimeError("checkpoint_prompt_adaln_disabled")
        if str(config.get("rope_type", "split")) != "split":
            raise RuntimeError("unsupported_checkpoint_rope_type")

        video_cfg = checkpoint_config(video_vae_path, "video")
        audio_cfg = checkpoint_config(audio_vae_path, "audio")
        geometry = build_geometry(frames_count, fps, width, height, video_cfg, audio_cfg)
        video_shape = tuple(geometry["video"]["latent_shape"])
        audio_shape = tuple(geometry["audio"]["latent_shape"])
        if args.audio_latent_count is not None:
            if isinstance(args.audio_latent_count, bool) or int(args.audio_latent_count) != args.audio_latent_count or int(args.audio_latent_count) <= 0:
                raise ValueError("audio_latent_count_must_be_a_positive_integer")
            audio_shape = (audio_shape[0], audio_shape[1], int(args.audio_latent_count), audio_shape[3])
        video_tokens = int(geometry["video"]["transformer_tokens"])
        audio_tokens = int(audio_shape[2])
        tensors = index_tensors(reader)
        adaln.DEVICE, adaln.DTYPE = device, dtype

        torch.manual_seed(args.seed)
        video_latent = torch.randn(video_shape, device=device, dtype=dtype)
        audio_reference_mode = args.audio_reference_latents is not None
        audio_reference_latents_cpu = None
        if audio_reference_mode:
            # Preserve the exact encoded reference on CPU for the returned
            # latent. The transformer consumes an FP16 working copy; casting
            # the source to FP16 must not be mistaken for sampler mutation.
            audio_reference_latents_cpu = torch.as_tensor(
                args.audio_reference_latents
            ).detach().to(device="cpu").contiguous().clone()
            if (audio_reference_latents_cpu.ndim != 4
                    or tuple(audio_reference_latents_cpu.shape[:2]) != tuple(audio_shape[:2])
                    or tuple(audio_reference_latents_cpu.shape[3:]) != tuple(audio_shape[3:])
                    or int(audio_reference_latents_cpu.shape[2]) != int(audio_shape[2])):
                raise ValueError("audio_reference_latent_geometry_mismatch")
            if not finite(audio_reference_latents_cpu):
                raise ValueError("audio_reference_latents_non_finite")
            audio_latent = audio_reference_latents_cpu.to(
                device=device, dtype=dtype
            ).contiguous()
            del audio_reference_latents_cpu
        else:
            audio_latent = torch.randn(audio_shape, device=device, dtype=dtype)
        # SetLatentNoiseMask(SolidMask(value=0)): the reference audio is
        # noised with fixed noise for the model input, then restored exactly
        # after each joint AV prediction by the all-zero denoise mask.
        audio_condition_latent = audio_latent if audio_reference_mode else None
        # Match the graph's Create Solid Mask geometry (target video W x H),
        # then resize it to the audio latent's (time, frequency) mask grid as
        # sampler mask preparation does. All-zero values remain exactly zero.
        if audio_reference_mode:
            video_sized_reference_mask = torch.zeros(
                (1, 1, height, width), device=device, dtype=dtype
            )
            audio_reference_noise_mask = torch.nn.functional.interpolate(
                video_sized_reference_mask,
                size=(int(audio_shape[2]), int(audio_shape[3])),
                mode="bilinear", align_corners=False,
            )
            del video_sized_reference_mask
        else:
            audio_reference_noise_mask = None
        # Reuse one fixed noise tensor for the preserved reference at every sigma.
        audio_reference_noise = (
            torch.randn_like(audio_condition_latent) if audio_reference_mode else None
        )
        # The audio stream participates in every AV transformer step, then
        # the all-zero denoise mask restores the supplied reference latent.
        audio_sample = audio_latent
        video_sample = video_latent
        context_video_clean = context_video_noise = None
        context_audio_clean = context_audio_noise = None
        context_video_count = context_audio_count = 0
        if audio_reference_mode and (args.video_context_latents is not None or args.audio_context_latents is not None):
            raise ValueError("audio_reference_and_latent_tail_context_are_mutually_exclusive")
        if (args.video_context_latents is None) != (args.audio_context_latents is None):
            raise ValueError("video_and_audio_context_latents_must_be_provided_together")
        if args.video_context_latents is not None:
            context_video_clean = torch.as_tensor(args.video_context_latents, device=device, dtype=dtype).contiguous()
            context_audio_clean = torch.as_tensor(args.audio_context_latents, device=device, dtype=dtype).contiguous()
            if (context_video_clean.ndim != 5 or context_audio_clean.ndim != 4
                    or tuple(context_video_clean.shape[:2]) != tuple(video_shape[:2])
                    or tuple(context_video_clean.shape[3:]) != tuple(video_shape[3:])
                    or tuple(context_audio_clean.shape[:2]) != tuple(audio_shape[:2])
                    or context_audio_clean.shape[3] != audio_shape[3]):
                raise ValueError("context_latent_geometry_mismatch")
            context_video_count = int(context_video_clean.shape[2])
            context_audio_count = int(context_audio_clean.shape[2])
            if (context_video_count <= 0 or context_audio_count <= 0
                    or context_video_count >= video_shape[2]
                    or context_audio_count >= audio_shape[2]):
                raise ValueError("context_latents_must_be_nonempty_and_leave_new_tokens")
            if not finite(context_video_clean, context_audio_clean):
                raise ValueError("context_latents_must_be_finite")
            context_video_noise = torch.randn_like(context_video_clean)
            context_audio_noise = torch.randn_like(context_audio_clean)
            video_sample[:, :, :context_video_count].copy_(context_video_clean + context_video_noise)
            audio_sample[:, :, :context_audio_count].copy_(context_audio_clean + context_audio_noise)
        if not finite(video_latent, audio_latent):
            raise RuntimeError("initial_noise_non_finite")
        video_tokens_in = video_latent.permute(0, 2, 3, 4, 1).reshape(1, video_tokens, 128)
        audio_tokens_in = audio_latent.permute(0, 2, 1, 3).reshape(1, audio_tokens, 128)
        video = project(video_tokens_in, tensors["patchify_proj.weight"],
                        tensors["patchify_proj.bias"], device)
        audio = project(audio_tokens_in, tensors["audio_patchify_proj.weight"],
                        tensors["audio_patchify_proj.bias"], device)
        del video_tokens_in, audio_tokens_in, video_latent, audio_latent
        if not finite(video, audio):
            raise RuntimeError("input_projection_non_finite")

        video_grid = make_video_patch_position_grid(
            video_shape[2], video_shape[3], video_shape[4], fps=fps,
            device=device, scale_factors=(8, 32, 32), causal_fix=True,
            temporal_start_index=args.video_position_start_index,
        )
        video_rope = video_split_rope_frequencies(
            video_grid, inner_dim=VIDEO_WIDTH, heads=32, theta=10000.0,
            max_positions=(20.0, 2048.0, 2048.0), dtype=dtype,
        )
        audio_bounds = audio_position_bounds(audio_tokens, device, start_index=args.audio_position_start_index)
        audio_rope = audio_split_rope(audio_bounds, dtype)
        video_cross_bounds = temporal_bounds(video_shape[2], device, fps, start_index=args.video_position_start_index).repeat_interleave(
            video_shape[3] * video_shape[4], dim=2
        )
        video_cross_rope = audio_split_rope(video_cross_bounds, dtype)
        if not finite(video_grid, video_rope[0], video_rope[1], audio_bounds,
                      audio_rope[0], audio_rope[1], video_cross_bounds,
                      video_cross_rope[0], video_cross_rope[1]):
            raise RuntimeError("production_rope_non_finite")

        tscale = float(config.get("timestep_scale_multiplier", 1000.0))
        avscale = float(config.get("av_ca_timestep_scale_multiplier", 1.0))
        if tscale <= 0 or avscale < 0:
            raise RuntimeError("invalid_checkpoint_timestep_scale")
        av_factor = avscale / tscale

        # Transfer the child-produced CPU conditioning data only after the
        # child has exited and the transformer stage is active.
        context_cpu = torch.from_numpy(context_array)
        mask_cpu = torch.from_numpy(mask_array)
        v_context = context_cpu[..., :VIDEO_WIDTH].to(device=device, dtype=dtype)
        a_context = context_cpu[..., VIDEO_WIDTH:].to(device=device, dtype=dtype)
        if (not finite(v_context, a_context) or mask_cpu.dtype != torch.bool
                or not bool(mask_cpu.all().item())):
            raise RuntimeError("transformer_context_transfer_invalid")
        del context_cpu, mask_cpu, context_array, mask_array

        input_tensors = {
            name: tensors[name] for name in (
                "patchify_proj.weight", "patchify_proj.bias",
                "audio_patchify_proj.weight", "audio_patchify_proj.bias",
            )
        }
        norm_eps = float(config.get("norm_eps", 1e-6))
        torch.cuda.synchronize(device)
        max_peak_allocated = 0
        max_peak_reserved = 0
        max_matrix_bytes = 0
        min_free_bytes = int(torch.cuda.mem_get_info()[0])
        completed_pairs = 0
        pass_count = 2 if audio_reference_mode else 1
        total_pairs = len(blocks) * steps * pass_count
        step_summaries = []
        output_finite = True
        latents_updated = False

        for pass_index in range(pass_count):
            reference_audio_pass = audio_reference_mode and pass_index == 0
            generated_audio_pass = audio_reference_mode and pass_index == 1
            if generated_audio_pass:
                video_condition_latent = video_sample.detach().clone()
                video_condition_noise = torch.randn_like(video_condition_latent)
                video_sample = video_condition_latent
                audio_sample = torch.randn(audio_shape, device=device, dtype=dtype)
            for step_index, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:]), 1):
                if context_video_count:
                    video_sample[:, :, :context_video_count].copy_(context_video_clean + sigma * context_video_noise)
                    audio_sample[:, :, :context_audio_count].copy_(context_audio_clean + sigma * context_audio_noise)
                video_model_input = (
                    video_condition_latent + sigma * video_condition_noise
                    if generated_audio_pass else video_sample
                )
                video_tokens_in = video_model_input.permute(0, 2, 3, 4, 1).reshape(1, video_tokens, 128)
                if reference_audio_pass:
                    audio_model_input = audio_condition_latent + sigma * audio_reference_noise
                else:
                    audio_model_input = audio_sample
                audio_tokens_in = audio_model_input.permute(0, 2, 1, 3).reshape(1, audio_tokens, 128)
                video = project(video_tokens_in, input_tensors["patchify_proj.weight"],
                                input_tensors["patchify_proj.bias"], device)
                audio = project(audio_tokens_in, input_tensors["audio_patchify_proj.weight"],
                                input_tensors["audio_patchify_proj.bias"], device)
                del video_tokens_in, audio_tokens_in
                if not finite(video, audio):
                    raise RuntimeError(f"input_projection_non_finite_step:{step_index}")
    
                # ComfyUI's noise mask blends latent values; it does not
                # change the model timestep. Both AV modalities receive sigma.
                video_timestep = sigma
                audio_timestep = sigma
                specs = {
                    "video_main": ("adaln_single", VIDEO_WIDTH, 9, video_timestep * tscale),
                    "audio_main": ("audio_adaln_single", AUDIO_WIDTH, 9, audio_timestep * tscale),
                    "video_prompt": ("prompt_adaln_single", VIDEO_WIDTH, 2, video_timestep * tscale),
                    "audio_prompt": ("audio_prompt_adaln_single", AUDIO_WIDTH, 2, audio_timestep * tscale),
                    "video_av": ("av_ca_video_scale_shift_adaln_single", VIDEO_WIDTH, 4, video_timestep * tscale),
                    "audio_av": ("av_ca_audio_scale_shift_adaln_single", AUDIO_WIDTH, 4, audio_timestep * tscale),
                    "a2v_gate": ("av_ca_a2v_gate_adaln_single", VIDEO_WIDTH, 1, audio_timestep * tscale * av_factor),
                    "v2a_gate": ("av_ca_v2a_gate_adaln_single", AUDIO_WIDTH, 1, video_timestep * tscale * av_factor),
                }
                outputs = {label: run_adaln(tensors, prefix, width, coeff, timestep)
                           for label, (prefix, width, coeff, timestep) in specs.items()}
                v_t = outputs["video_main"].expand(1, video_tokens, 9, VIDEO_WIDTH)
                a_t = outputs["audio_main"].expand(1, audio_tokens, 9, AUDIO_WIDTH)
                v_av_scale_t = outputs["video_av"].reshape(1, 1, 4 * VIDEO_WIDTH)
                a_av_scale_t = outputs["audio_av"].reshape(1, 1, 4 * AUDIO_WIDTH)
                v_av_gate_t = outputs["a2v_gate"].reshape(1, 1, VIDEO_WIDTH)
                a_av_gate_t = outputs["v2a_gate"].reshape(1, 1, AUDIO_WIDTH)
                video_output_embedding = output_timestep_embedding(
                    tensors, "adaln_single", VIDEO_WIDTH, video_timestep * tscale
                )
                audio_output_embedding = output_timestep_embedding(
                    tensors, "audio_adaln_single", AUDIO_WIDTH, audio_timestep * tscale
                )
                torch.cuda.synchronize(device)
                baseline_allocated = snapshot()["allocated_bytes"]
                safety_bytes = args.safety_free_mib * 1024 * 1024
                torch.cuda.reset_peak_memory_stats(device)
    
                for position, block in enumerate(blocks, 1):
                    video, audio, matrix_bytes = execute_block(
                        reader, block, video, audio, v_context, a_context,
                        v_t, a_t, v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t,
                        video_grid, audio_rope, video_cross_rope, device, dtype, safety_bytes,
                        v_prompt_t=outputs["video_prompt"], a_prompt_t=outputs["audio_prompt"],
                        lora_store=lora_store, tensor_index=block_tensor_index,
                    )
                    torch.cuda.synchronize(device)
                    max_peak_allocated = max(max_peak_allocated, int(torch.cuda.max_memory_allocated(device)))
                    max_peak_reserved = max(max_peak_reserved, int(torch.cuda.max_memory_reserved(device)))
                    max_matrix_bytes = max(max_matrix_bytes, matrix_bytes)
                    min_free_bytes = min(min_free_bytes, int(torch.cuda.mem_get_info()[0]))
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(device)
                    after = snapshot()
                    if after["allocated_bytes"] > baseline_allocated + 4 * 1024 * 1024:
                        raise RuntimeError(f"block_gpu_release_failed:step={step_index},block={block}")
                    if not finite(video, audio):
                        raise RuntimeError(f"block_output_non_finite:step={step_index},block={block}")
                    completed_pairs += 1
                    # Windows working-set trimming is expensive; do it once per 7
                    # completed transformer blocks, not after every block.
                    if completed_pairs % 7 == 0:
                        if not trim_working_set() and sys.platform == "win32":
                            raise RuntimeError("working_set_trim_failed")
                    # Emit progress after every completed transformer block.
                    print(json.dumps({
                            "event": "block_progress", "pass": pass_index + 1,
                            "step": step_index, "steps": steps,
                            "completed_pairs": completed_pairs, "total_pairs": total_pairs,
                            "completed_blocks": position, "total_blocks": len(blocks),
                            "last_block": block, "allocated_bytes": after["allocated_bytes"],
                            "reserved_bytes": after["reserved_bytes"], "free_bytes": after["free_bytes"],
                            "peak_allocated_bytes": max_peak_allocated,
                            "peak_reserved_bytes": max_peak_reserved,
                            "elapsed_seconds": round(time.perf_counter() - started, 3),
                    }, separators=(",", ":")), file=sys.stderr, flush=True)
                    torch.cuda.reset_peak_memory_stats(device)
    
                video_velocity_tokens = output_head(video, video_output_embedding, tensors, "video", VIDEO_WIDTH, norm_eps)
                audio_velocity_tokens = output_head(audio, audio_output_embedding, tensors, "audio", AUDIO_WIDTH, norm_eps)
                video_velocity = video_velocity_tokens.reshape(
                    video_shape[0], video_shape[2], video_shape[3], video_shape[4], 128
                ).permute(0, 4, 1, 2, 3).contiguous()
                audio_velocity = audio_velocity_tokens.reshape(
                    audio_shape[0], audio_shape[2], audio_shape[1], audio_shape[3]
                ).permute(0, 2, 1, 3).contiguous()
                if tuple(video_velocity.shape) != video_shape or tuple(audio_velocity.shape) != audio_shape:
                    raise RuntimeError(f"output_unpatchify_shape_mismatch:step={step_index}")
                video_x0 = video_model_input - sigma * video_velocity
                video_prediction_next = video_model_input + (
                    (video_model_input - video_x0) / sigma
                ) * (sigma_next - sigma)
                video_next = video_condition_latent if generated_audio_pass else video_prediction_next
                if reference_audio_pass:
                    audio_x0 = audio_model_input - sigma * audio_velocity
                    audio_prediction_next = audio_model_input + (
                        (audio_model_input - audio_x0) / sigma
                    ) * (sigma_next - sigma)
                    audio_next = (
                        audio_prediction_next * audio_reference_noise_mask
                        + audio_condition_latent * (1.0 - audio_reference_noise_mask)
                    )
                else:
                    audio_x0 = audio_sample - sigma * audio_velocity
                    audio_next = audio_sample + (
                        (audio_sample - audio_x0) / sigma
                    ) * (sigma_next - sigma)
                    audio_prediction_next = audio_next
                step_finite = finite(
                    video_velocity, audio_velocity, video_x0, audio_x0,
                    video_next, audio_next, audio_prediction_next
                )
                if not step_finite:
                    raise RuntimeError(f"denoising_step_non_finite:{step_index}")
                video_changed = not torch.equal(video_next, video_sample)
                audio_changed = not torch.equal(audio_next, audio_sample)
                if reference_audio_pass:
                    step_changed = video_changed
                elif generated_audio_pass:
                    step_changed = audio_changed
                else:
                    step_changed = video_changed and audio_changed
                if not step_changed:
                    raise RuntimeError(f"denoising_step_latents_unchanged:{step_index}")
                output_finite = output_finite and step_finite
                latents_updated = latents_updated or step_changed
                step_checksum = float(video_next.float().sum().item() + audio_prediction_next.float().sum().item())
                if not np.isfinite(step_checksum):
                    raise RuntimeError(f"denoising_step_checksum_non_finite:{step_index}")
                step_summaries.append({"step": step_index, "pass": pass_index + 1,
                                       "sigma": sigma, "sigma_next": sigma_next,
                                       "finite": step_finite, "video_updated": video_changed,
                                       "audio_updated": audio_changed,
                                       "checksum": round(step_checksum, 6)})
                del video, audio, video_velocity_tokens, audio_velocity_tokens
                del video_velocity, audio_velocity, video_x0, audio_x0
                del video_output_embedding, audio_output_embedding
                del v_t, a_t, v_av_scale_t, a_av_scale_t, v_av_gate_t, a_av_gate_t
                del outputs, specs
                video_sample = video_next
                audio_sample = audio_next
                if context_video_count:
                    video_sample[:, :, :context_video_count].copy_(context_video_clean + sigma_next * context_video_noise)
                    audio_sample[:, :, :context_audio_count].copy_(context_audio_clean + sigma_next * context_audio_noise)
                del video_next, audio_next, audio_prediction_next, audio_model_input
                del video_model_input, video_prediction_next
                torch.cuda.synchronize(device)
                if not finite(video_sample, audio_sample):
                    raise RuntimeError(f"updated_latents_non_finite:{step_index}")
    
        checksum = float(video_sample.float().sum().item() + audio_sample.float().sum().item())
        output_shapes = [list(video_sample.shape), list(audio_sample.shape)]
        video_latent_cpu = video_sample.detach().to(device="cpu", dtype=torch.float32).contiguous()
        audio_latent_cpu = audio_sample.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        del video_sample, audio_sample, v_context, a_context
        if audio_condition_latent is not None:
            del audio_condition_latent, audio_reference_noise_mask, audio_reference_noise
        if audio_reference_mode:
            del video_condition_latent, video_condition_noise
        del tensors, input_tensors, video_grid, video_rope, audio_bounds, audio_rope
        del video_cross_bounds, video_cross_rope
        block_tensor_index = None
        del reader
        reader = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        cleanup = snapshot()
        decoded = {"video_vae": None, "audio_vae": None, "mux": None,
                   "video": None, "audio": None, "sample_rate": None}
        if args.decode_output:
            print(json.dumps({"event":"stage","stage":"decoding","progress":0.00}),file=sys.stderr,flush=True)
            decoded = decode_latents(video_latent_cpu, audio_latent_cpu, args.output, video_vae_path=video_vae_path, audio_vae_path=audio_vae_path, frames_count=frames_count, width=width, height=height, fps=fps)
        media_result = {"video_vae": decoded["video_vae"], "audio_vae": decoded["audio_vae"], "mux": decoded["mux"]}
        if args.return_latents:
            latent_result = {"video": video_latent_cpu, "audio": audio_latent_cpu}
        else:
            latent_result = None
        del video_latent_cpu, audio_latent_cpu, context_video_clean, context_video_noise
        del context_audio_clean, context_audio_noise
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        result = {
            "status": "ok" if output_finite and np.isfinite(checksum) and cleanup["allocated_bytes"] <= 16 * 1024 * 1024 else "error",
            "test": "real_input_conditioned_video_audio_generation",
            "conditioning": {
                **conditioning_info,
                "isolated_child_process": True,
                "child_exited_before_transformer_reader_open": conditioning_process_exited,
                "llama_cpp_absent_in_transformer_process": True,
            },
            "media": media_result["mux"],
            "video_vae": media_result["video_vae"],
            "audio_vae": media_result["audio_vae"],
            "ffmpeg": Path(ffmpeg_path).name if ffmpeg_path else None,
            "real_gguf_weights": True,
            "lora": {"enabled": lora_store is not None,
                     "scale": float(args.lora_scale) if lora_store is not None else 0.0,
                     "adapter_modules": lora_store.module_count if lora_store is not None else 0},
            "production_geometry": {
                "video_latent": list(video_shape), "video_tokens": video_tokens,
                "audio_latent": list(audio_shape), "audio_tokens": audio_tokens,
                "video_latent_final": output_shapes[0], "audio_latent_final": output_shapes[1],
                "fps": fps, "width": width, "height": height,
            },
            "real_inputs": [
                "gaussian_video_audio_latents", "video_audio_input_projections",
                "video_self_rope", "audio_self_rope", "video_cross_rope",
                "all_eight_real_adaln_paths", "real_gemma_projection_connector_context",
                "real_video_audio_output_heads", "real_output_timestep_embeddings",
                *(["fixed_audio_reference_latents", "generated_audio_with_video_conditioning_second_pass"] if audio_reference_mode else []),
            ],
            "sampler": {"steps": steps, "sigma_schedule": list(sigmas),
                "canonical_eight_step_schedule": steps == 8,
                "schedule_method": "piecewise_linear_resample_of_canonical_distilled_schedule",
                "cfg": False, "norm_eps": norm_eps,
                "all_steps_finite": output_finite, "all_video_steps_updated": latents_updated,
                "audio_reference_fixed": audio_reference_mode,
                "audio_reference_noise_mask": "all_zero" if audio_reference_mode else None,
                "audio_reference_preserved_in_conditioning": audio_reference_mode,
                "audio_reference_masked_input": "reference_plus_sigma_fixed_noise" if audio_reference_mode else None,
                "audio_reference_sampler_output": "generated_audio_from_video_conditioned_second_pass" if audio_reference_mode else None,
                "audio_reference_sampling_passes": pass_count,
                "video_conditioning_noise_mask": "all_zero" if audio_reference_mode else None,
                "reference_lane_timestep": 0.0 if audio_reference_mode else None,
                "step_summaries": step_summaries},
            "block_step_pairs_completed": completed_pairs,
            "block_step_pairs_total": total_pairs,
            "output_shapes": output_shapes,
            "output_finite": output_finite,
            "latent_update_verified": latents_updated,
            "block_weights_released_each_boundary": True,
            "cuda": {
                "device": torch.cuda.get_device_name(device),
                "baseline_allocated": baseline_allocated,
                "peak_allocated": max_peak_allocated,
                "peak_reserved": max_peak_reserved,
                "min_free": min_free_bytes,
                "after_cleanup_allocated": cleanup["allocated_bytes"],
                "after_cleanup_reserved": cleanup["reserved_bytes"],
            },
            "ram": ram_snapshot(),
            "checksum": round(checksum, 6),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        if latent_result is not None:
            result["latents"] = latent_result
        return (0 if result["status"] == "ok" else 1), result, decoded["video"], decoded["audio"], decoded["sample_rate"]
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return 1, {
            "status": "error",
            "test": "real_input_conditioned_video_audio_generation",
            "error_type": type(exc).__name__,
            "error": str(exc)[:220],
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }, None, None, None
    finally:
        block_tensor_index = None
        if reader is not None:
            del reader
        if lora_store is not None:
            lora_store.close()
        adaln.DEVICE, adaln.DTYPE = previous_device, previous_dtype
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

