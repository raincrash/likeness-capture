"""Load a Hugging Face transformers SAM 2.1 checkpoint (``Sam2VideoModel``, safetensors) into MLX.

Parameter names are identical to the reference; conversion only re-lays-out convolution kernels for MLX's
channels-last convs and drops the few tensors this port does not use.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from .config import Sam2Config
from .model import Sam2VideoModel

DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}

# Mask prompts are not ported (mask_embed, mask_downsample); no_memory_positional_encoding is unused upstream too.
IGNORED_PREFIXES = ("prompt_encoder.mask_embed.", "mask_downsample.", "no_memory_positional_encoding")
# 4-D tensors that are parameters, not conv kernels.
NOT_KERNELS = ("pos_embed", "pos_embed_window", "memory_temporal_positional_encoding")
# torch ConvTranspose2d kernels are (in, out, kh, kw); MLX wants (out, kh, kw, in).
TRANSPOSED_CONVS = ("mask_decoder.upscale_conv1.weight", "mask_decoder.upscale_conv2.weight")


def convert_state_dict(state: dict[str, mx.array | np.ndarray]) -> dict[str, mx.array]:
    """transformers state dict (any array type) -> MLX parameter dict for :class:`Sam2VideoModel`."""
    out = {}
    for name, w in state.items():
        for prefix in ("sam2_video.", "model."):
            name = name.removeprefix(prefix)
        if name.startswith(IGNORED_PREFIXES):
            continue
        w = mx.array(w) if not isinstance(w, mx.array) else w
        if w.ndim == 4 and name.rsplit(".", 1)[-1] not in NOT_KERNELS:
            w = w.transpose(1, 2, 3, 0) if name in TRANSPOSED_CONVS else w.transpose(0, 2, 3, 1)
        out[name] = w
    return out


def model_from_state_dict(config: dict | Sam2Config, state: dict, dtype: str = "float32") -> Sam2VideoModel:
    """Build a :class:`Sam2VideoModel` from a config dict and a transformers state dict (strict: all names must match)."""
    cfg = config if isinstance(config, Sam2Config) else Sam2Config.from_dict(config)
    model = Sam2VideoModel(cfg)
    model.load_weights(list(convert_state_dict(state).items()), strict=True)
    if dtype != "float32":
        model.set_dtype(DTYPES[dtype])
    mx.eval(model.parameters())
    return model


def load(name_or_path: str | Path, dtype: str = "float32") -> Sam2VideoModel:
    """Load from a folder holding config.json and *.safetensors, or a registry name resolved by core.weights
    (which never downloads: it raises FileNotFoundError with the fetch command when the weights are absent)."""
    path = Path(name_or_path)
    if not path.is_dir():
        from ... import models  # noqa: F401  (registers the model cards)
        from ...core.weights import resolve

        path = resolve(str(name_or_path))
    config = json.loads((path / "config.json").read_text())
    state = {}
    for f in sorted(path.glob("*.safetensors")):
        state.update(mx.load(str(f)))
    if not state:
        raise FileNotFoundError(f"no .safetensors weights in {path}")
    return model_from_state_dict(config, state, dtype)
