"""Input preparation identical to ``transformers.DPTImageProcessor`` as configured for Depth Anything V2.

    image (H, W, 3) uint8
      resize keeping the aspect ratio so that the side scaled least lands on 518, both sides rounded to
      multiples of 14 (PIL bicubic on uint8, like the processor's PIL backend)
      (x / 255 - ImageNet mean) / ImageNet std
    -> (1, h, w, 3) float32
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

IMAGE_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], np.float32)


def resize_output_size(height: int, width: int, size: int = 518, multiple: int = 14) -> tuple[int, int]:
    """DPT's keep-aspect-ratio target size: scale as little as possible, round each side to a multiple."""
    scale_h, scale_w = size / height, size / width
    if abs(1 - scale_w) < abs(1 - scale_h):
        scale_h = scale_w  # fit width
    else:
        scale_w = scale_h  # fit height

    def constrain(v: float) -> int:
        x = round(v / multiple) * multiple
        return x if x >= multiple else math.ceil(v / multiple) * multiple

    return constrain(scale_h * height), constrain(scale_w * width)


def preprocess(image: np.ndarray, size: int = 518, multiple: int = 14) -> np.ndarray:
    """(H, W, 3) uint8 -> (1, h, w, 3) float32 with h, w multiples of ``multiple`` (see module docstring)."""
    h, w = resize_output_size(*image.shape[:2], size=size, multiple=multiple)
    resized = np.asarray(Image.fromarray(image).resize((w, h), resample=Image.Resampling.BICUBIC))
    x = (resized.astype(np.float32) * np.float32(1 / 255) - IMAGE_MEAN) / IMAGE_STD
    return x[None]
