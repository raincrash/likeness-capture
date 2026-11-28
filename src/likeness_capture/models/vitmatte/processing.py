"""Input preparation identical to ``transformers.VitMatteImageProcessor`` (numpy only, NHWC output).

    image (H, W, 3) uint8, trimap (H, W) uint8 {0 bg, 128 unknown, 255 fg}
      rgb   = (image / 255 - 0.5) / 0.5
      tri   = trimap / 255                      (not normalised)
      x     = concat([rgb, tri], channel)       (H, W, 4)
      zero-pad bottom/right to multiples of size_divisor (32)
    -> (1, Hp, Wp, 4) float32
"""

from __future__ import annotations

import numpy as np

IMAGE_MEAN = np.array([0.5, 0.5, 0.5], np.float32)
IMAGE_STD = np.array([0.5, 0.5, 0.5], np.float32)


def preprocess(image: np.ndarray, trimap: np.ndarray, size_divisor: int = 32) -> np.ndarray:
    """(H, W, 3) uint8 + (H, W) uint8 -> (1, Hp, Wp, 4) float32, Hp and Wp the next multiples of size_divisor."""
    if image.shape[:2] != trimap.shape[:2]:
        raise ValueError(f"image {image.shape[:2]} and trimap {trimap.shape[:2]} differ in size")
    rgb = (image.astype(np.float32) * np.float32(1 / 255) - IMAGE_MEAN) / IMAGE_STD
    tri = trimap.astype(np.float32)[..., None] * np.float32(1 / 255)
    x = np.concatenate([rgb, tri], axis=-1)
    h, w = x.shape[:2]
    x = np.pad(x, [(0, (-h) % size_divisor), (0, (-w) % size_divisor), (0, 0)])
    return x[None]
