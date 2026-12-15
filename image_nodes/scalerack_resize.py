"""Scalerack-based image resize-to-cover and center-crop node."""
from __future__ import annotations

import math

import torch


class ScalerackImageResizeCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "target_width": ("INT", {"default": 512, "min": 1, "max": 16384}),
                "target_height": ("INT", {"default": 512, "min": 1, "max": 16384}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "resize_crop"
    CATEGORY = "image/Scalerack"

    def resize_crop(self, image, target_width, target_height):
        if not torch.is_tensor(image) or image.ndim != 4:
            raise ValueError("image_must_be_bhwc_tensor")
        batch, source_height, source_width, channels = image.shape
        if batch < 1 or source_height < 1 or source_width < 1:
            raise ValueError("image_dimensions_must_be_nonzero")
        if channels not in (3, 4):
            raise ValueError("image_must_have_3_or_4_channels")

        target_width = int(target_width)
        target_height = int(target_height)
        if target_width < 1 or target_height < 1:
            raise ValueError("target_dimensions_must_be_positive")

        try:
            import numpy as np
            import scalerack
        except ImportError as exc:
            raise RuntimeError(
                "Scalerack is required; install it with: pip install scalerack"
            ) from exc

        source = image.detach().to(device="cpu", dtype=torch.float32).contiguous()
        scale = max(target_width / source_width, target_height / source_height)
        resized_width = max(target_width, int(math.ceil(source_width * scale)))
        resized_height = max(target_height, int(math.ceil(source_height * scale)))

        output_images = []
        for index in range(batch):
            frame = np.ascontiguousarray(source[index].numpy(), dtype=np.float32)
            if not np.isfinite(frame).all():
                raise ValueError("input_image_contains_non_finite_values")

            resized = scalerack.magic_kernel_sharp(
                frame,
                width=resized_width,
                height=resized_height,
                version=2021,
            )
            resized = np.asarray(resized, dtype=np.float32)
            if resized.shape != (resized_height, resized_width, channels):
                raise RuntimeError("scalerack_returned_unexpected_image_shape")

            left = (resized_width - target_width) // 2
            top = (resized_height - target_height) // 2
            cropped = np.ascontiguousarray(
                resized[top:top + target_height, left:left + target_width]
            )
            output_images.append(torch.from_numpy(cropped))

        result = torch.stack(output_images, dim=0)
        result = result.clamp_(0.0, 1.0)
        return (result.to(device=image.device, dtype=image.dtype),)


NODE_CLASS_MAPPINGS = {"ScalerackImageResizeCrop": ScalerackImageResizeCrop}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ScalerackImageResizeCrop": "Scalerack Image Resize & Crop"
}
