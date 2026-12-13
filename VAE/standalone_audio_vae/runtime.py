# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from ComfyUI (https://github.com/Comfy-Org/ComfyUI), GPL-3.0.
# Audio DSP helpers are adapted from TorchAudio and retain their BSD-2-Clause notice.
from __future__ import annotations

import gc
from pathlib import Path

import torch
from safetensors import safe_open

from .audio_vae import AudioVAE

# ComfyUI's LTX Audio VAE wrapper uses downscale_ratio=4096 and crops
# waveform input to a centered multiple of this value before encoding.
COMFY_AUDIO_INPUT_CROP = 4096


class StandaloneAudioVAE:
    """Standalone Audio VAE with CPU-resident weights and component-wise CUDA staging.

    The checkpoint is retained in host RAM as FP32 model parameters. Encoding
    stages only the autoencoder; decoding stages the autoencoder for latent
    denormalization/mel decode, then stages the vocoder separately. The full
    autoencoder+vocoder is never resident on the 4 GB CUDA device together.
    """

    compute_dtype = torch.float32

    def __init__(self, checkpoint: str, device: str = "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("Standalone Audio VAE requires CUDA; CPU fallback is disabled.")
        self.checkpoint = str(Path(checkpoint).expanduser())
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Standalone Audio VAE component staging requires a CUDA device.")
        if not Path(self.checkpoint).is_file():
            raise FileNotFoundError(self.checkpoint)

        with safe_open(self.checkpoint, framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            if not metadata.get("config"):
                raise RuntimeError("Audio VAE checkpoint is missing config metadata.")

            # Construct once on CPU. Stream checkpoint tensors directly into
            # their destination parameters to avoid retaining a second full
            # FP32 state dictionary during loading.
            model = AudioVAE(metadata).eval()
            model_state = model.state_dict()
            checkpoint_keys = set(f.keys())
            mapped_keys = {}
            for key in checkpoint_keys:
                if key.startswith("audio_vae."):
                    mapped = "autoencoder." + key[len("audio_vae."):]
                elif key.startswith("vocoder."):
                    mapped = key
                else:
                    raise RuntimeError(f"Unexpected Audio VAE checkpoint prefix: {key}")
                mapped_keys[key] = mapped

            expected = set(model_state)
            supplied = set(mapped_keys.values())
            missing = sorted(expected - supplied)
            unexpected = sorted(supplied - expected)
            if missing or unexpected:
                raise RuntimeError(
                    "Audio VAE checkpoint key mismatch: "
                    f"missing={len(missing)} unexpected={len(unexpected)}; "
                    f"first_missing={missing[:8]} first_unexpected={unexpected[:8]}"
                )

            shape_errors = []
            for source_key, target_key in mapped_keys.items():
                source_shape = tuple(f.get_slice(source_key).get_shape())
                target_shape = tuple(model_state[target_key].shape)
                if source_shape != target_shape:
                    shape_errors.append((source_key, source_shape, target_shape))
                    if len(shape_errors) >= 8:
                        break
            if shape_errors:
                raise RuntimeError(f"Audio VAE checkpoint shape mismatch: {shape_errors}")

            with torch.no_grad():
                for source_key, target_key in mapped_keys.items():
                    source = f.get_tensor(source_key)
                    target = model_state[target_key]
                    target.copy_(source.to(device="cpu", dtype=target.dtype))
                    del source

        del model_state
        self.model = model
        self.closed = False
        self.loaded_tensor_count = len(mapped_keys)
        self._active_component = None

    def _stage(self, component: str) -> torch.nn.Module:
        if self.closed:
            raise RuntimeError("Audio VAE is closed")
        if component not in ("autoencoder", "vocoder"):
            raise ValueError(f"Unknown Audio VAE component: {component}")
        if self._active_component not in (None, component):
            self._offload_active()
        module = getattr(self.model, component)
        if self._active_component != component:
            module.to(device=self.device, dtype=self.compute_dtype)
            self._active_component = component
        return module

    def _offload_active(self):
        component = self._active_component
        if component is None:
            return
        module = getattr(self.model, component)
        module.to(device="cpu", dtype=self.compute_dtype)
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._active_component = None

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor, sample_rate: int = 44100):
        if self.closed:
            raise RuntimeError("Audio VAE is closed")
        if waveform.ndim != 3:
            raise ValueError(f"Expected waveform [B,C,L], got {tuple(waveform.shape)}")

        # Preserve the existing CUDA waveform/preprocessing behavior and
        # ComfyUI centered 4096-sample crop contract.
        waveform = waveform.to(self.device)
        length = waveform.shape[-1]
        cropped_length = (length // COMFY_AUDIO_INPUT_CROP) * COMFY_AUDIO_INPUT_CROP
        offset = (length % COMFY_AUDIO_INPUT_CROP) // 2
        waveform = waveform[..., offset:offset + cropped_length].contiguous()

        self._stage("autoencoder")
        try:
            return self.model.encode(waveform, sample_rate=sample_rate)
        finally:
            self._offload_active()

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor):
        if self.closed:
            raise RuntimeError("Audio VAE is closed")

        # Keep the established normalized-latent -> denormalized latent ->
        # causal mel decode -> vocoder order, but never co-reside both modules.
        latent_shape = tuple(latents.shape)
        latent_device = latents.to(self.device)
        self._stage("autoencoder")
        try:
            denormalized = self.model.normalizer.denormalize(latent_device)
            target_shape = self.model.target_shape_from_latents(latent_shape)
            mel_spec = self.model.autoencoder.decode(
                denormalized, target_shape=target_shape
            )
        finally:
            self._offload_active()

        self._stage("vocoder")
        try:
            return self.model.run_vocoder(mel_spec)
        finally:
            self._offload_active()

    @property
    def output_sample_rate(self):
        return int(self.model.output_sample_rate)

    @property
    def first_stage_model(self):
        # Compatibility facade for the Studio engine's latent-shape contract.
        return self

    @property
    def latent_channels(self):
        return int(self.model.latent_channels)

    @property
    def latent_dim(self):
        return 2

    @property
    def latent_frequency_bins(self):
        return int(self.model.latent_frequency_bins)

    def num_of_latents_from_frames(self, frames_number: int, frame_rate: float) -> int:
        return int(self.model.num_of_latents_from_frames(frames_number, frame_rate))

    def close(self):
        if not self.closed:
            self._offload_active()
            del self.model
            self.closed = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
