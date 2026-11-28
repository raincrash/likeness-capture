"""likeness-capture: video to training-ready datasets for Gaussian splats and avatars, on Apple silicon.

The pipeline runs from the command line (``likeness-capture run``). The MLX models are also usable on their own:

    from likeness_capture import Sam2Video, Matter, DepthEstimator

    sam = Sam2Video.from_pretrained("sam2.1-hiera-large")
    sam.init(frames)                                   # image paths or (H, W, 3) uint8 arrays
    sam.add_prompt(0, points=[[640, 360]])
    masks = {i: logits > 0 for i, logits in sam.propagate()}

    alpha = Matter("vitmatte-base")(frame, masks[0])   # (H, W) uint8 alpha, hair included
    depth = DepthEstimator()(frame)                    # (H, W) float32 relative inverse depth
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from . import models  # noqa: F401  (registers the model cards)
from .core.weights import resolve
from .models.common import to_dtype
from .models.sam2 import Sam2Video

__all__ = ["DepthEstimator", "Matter", "Sam2Video"]


class Matter:
    """ViTMatte alpha matting from a binary mask (the trimap is built around the mask's edge)."""

    def __init__(self, name: str = "vitmatte-base", dtype: str = "float32", trimap_px: float = 12):
        from .models.vitmatte import load

        self.model = load(resolve(name), dtype=dtype)
        self.dtype, self.trimap_px = to_dtype(dtype), trimap_px

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 + (H, W) mask (nonzero = subject) -> (H, W) uint8 alpha."""
        from .stages.matte import matte_frame, trimap_radius

        mask = (np.asarray(mask) > 0).astype(np.uint8) * 255
        return matte_frame(self.model, image, mask, trimap_radius(self.trimap_px, mask), self.dtype)


class DepthEstimator:
    """Depth Anything V2 relative depth (Small is Apache-2.0; Base and Large are non-commercial)."""

    def __init__(self, name: str = "depth-anything-v2-small", dtype: str = "float32"):
        from .models.depth_anything import load

        self.model = load(resolve(name), dtype=dtype)
        self.dtype = to_dtype(dtype)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 -> (H, W) float32 relative inverse depth (larger = nearer)."""
        from .stages.priors import predict_inverse_depth

        return predict_inverse_depth(self.model, image, self.dtype)


del mx
