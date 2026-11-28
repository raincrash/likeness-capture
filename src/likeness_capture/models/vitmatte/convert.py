"""Load a transformers ViTMatte checkpoint (``config.json`` + ``model.safetensors``) into the MLX port.

The MLX module tree mirrors ``VitMatteForImageMatting`` key for key, so conversion only drops BatchNorm's
``num_batches_tracked`` and transposes conv kernels to channels-last (see ``models.common.load_torch_state_dict``).

    from likeness_capture.core.weights import resolve
    model = load(resolve("vitmatte-small"), dtype="float16")
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..common import load_torch_state_dict, to_dtype
from .model import VitMatteConfig, VitMatteForImageMatting


def convert(config: VitMatteConfig, state_dict: Mapping[str, np.ndarray | mx.array]) -> VitMatteForImageMatting:
    """Build the MLX model for ``config`` and load a transformers state dict (float32)."""
    return load_torch_state_dict(VitMatteForImageMatting(config), state_dict)


def load(path: str | Path, dtype: str = "float32") -> VitMatteForImageMatting:
    """Model from a local checkpoint folder holding ``config.json`` and ``model.safetensors``."""
    path = Path(path)
    config = VitMatteConfig.from_dict(json.loads((path / "config.json").read_text()))
    model = convert(config, mx.load(str(path / "model.safetensors")))
    model.set_dtype(to_dtype(dtype))
    mx.eval(model.parameters())
    return model
