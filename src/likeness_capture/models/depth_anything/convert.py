"""Load a transformers Depth Anything checkpoint (``config.json`` + ``model.safetensors``) into the MLX port.

Names follow the transformers v5 module tree. Checkpoints on the Hub predate the v5 DINOv2 attention rename,
so ``RENAMES`` maps the legacy keys (``attention.attention.query`` -> ``attention.q_proj``, ...), as transformers
does on load. The unused pretraining ``mask_token`` is dropped and conv kernels go channels-last.

    from likeness_capture.core.weights import resolve
    model = load(resolve("depth-anything-v2-small"), dtype="float16")
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..common import load_torch_state_dict, to_dtype
from .model import DepthAnythingConfig, DepthAnythingForDepthEstimation

RENAMES = [
    (r"attention\.attention\.query\.", "attention.q_proj."),
    (r"attention\.attention\.key\.", "attention.k_proj."),
    (r"attention\.attention\.value\.", "attention.v_proj."),
    (r"attention\.output\.dense\.", "attention.o_proj."),
]
IGNORE = [r"embeddings\.mask_token$"]


def convert(
    config: DepthAnythingConfig, state_dict: Mapping[str, np.ndarray | mx.array]
) -> DepthAnythingForDepthEstimation:
    """Build the MLX model for ``config`` and load a transformers state dict (legacy or v5 names; float32)."""
    return load_torch_state_dict(DepthAnythingForDepthEstimation(config), state_dict, renames=RENAMES, ignore=IGNORE)


def load(path: str | Path, dtype: str = "float32") -> DepthAnythingForDepthEstimation:
    """Model from a local checkpoint folder holding ``config.json`` and ``model.safetensors``."""
    path = Path(path)
    config = DepthAnythingConfig.from_dict(json.loads((path / "config.json").read_text()))
    model = convert(config, mx.load(str(path / "model.safetensors")))
    model.set_dtype(to_dtype(dtype))
    mx.eval(model.parameters())
    return model
