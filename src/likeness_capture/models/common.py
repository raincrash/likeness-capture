"""Shared pieces of the MLX ViT ports: PyTorch-exact resampling, dtypes and state-dict conversion.

Layout convention: every MLX module here is channels-last (NHWC), the native MLX layout. The PyTorch
references are NCHW; conversion transposes convolution kernels, nothing else.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DTYPES: dict[str, mx.Dtype] = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}


def to_dtype(name: str | mx.Dtype) -> mx.Dtype:
    """'float16' -> mx.float16 (an mx.Dtype passes through)."""
    if isinstance(name, mx.Dtype):
        return name
    if name not in DTYPES:
        raise ValueError(f"unsupported dtype {name!r}; use one of {sorted(DTYPES)}")
    return DTYPES[name]


# --------------------------------------------------------------------------------------------------------------
# Resampling that matches torch.nn.functional.interpolate exactly.
# --------------------------------------------------------------------------------------------------------------


def _cubic_weights(t: np.ndarray, a: float = -0.75) -> np.ndarray:
    """Keys cubic convolution weights for taps at offsets -1, 0, 1, 2; PyTorch uses a = -0.75. (n,) -> (n, 4)."""

    def near(x):  # |x| <= 1
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def far(x):  # 1 < |x| < 2
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    return np.stack([far(t + 1), near(t), near(1 - t), far(2 - t)], axis=1)


def resample_taps(n_in: int, n_out: int, mode: str, align_corners: bool) -> tuple[np.ndarray, np.ndarray]:
    """Source indices and weights of a 1-D resize, as torch computes them for an explicit output size.

    Returns ``idx`` (n_out, k) int32 and ``w`` (n_out, k) float32, with k = 2 for "linear" and 4 for "cubic",
    so that ``out[i] = sum_k w[i, k] * in[idx[i, k]]``.
    """
    dst = np.arange(n_out, dtype=np.float64)
    if align_corners:
        src = dst * ((n_in - 1) / (n_out - 1) if n_out > 1 else 0.0)
    else:
        src = (dst + 0.5) * (n_in / n_out) - 0.5
    if mode == "linear":
        if not align_corners:
            src = np.maximum(src, 0.0)  # torch clamps negative source coordinates for linear modes only
        i0 = np.floor(src).astype(np.int64)
        i0 = np.minimum(i0, n_in - 1)
        lam = src - i0
        idx = np.stack([i0, np.minimum(i0 + 1, n_in - 1)], axis=1)
        w = np.stack([1 - lam, lam], axis=1)
    elif mode == "cubic":
        i0 = np.floor(src).astype(np.int64)
        idx = np.clip(i0[:, None] + np.arange(-1, 3)[None, :], 0, n_in - 1)  # border taps are clamped
        w = _cubic_weights(src - i0)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return idx.astype(np.int32), w.astype(np.float32)


def resize_axis(x: mx.array, n_out: int, axis: int, mode: str = "linear", align_corners: bool = False) -> mx.array:
    """Resize one axis of ``x`` to ``n_out`` samples (torch ``interpolate`` semantics, see :func:`resample_taps`)."""
    axis = axis % x.ndim
    n_in = x.shape[axis]
    if n_in == n_out:
        return x
    idx, w = resample_taps(n_in, n_out, mode, align_corners)
    bshape = [1] * x.ndim
    bshape[axis] = n_out
    out = None
    for k in range(idx.shape[1]):
        term = mx.take(x, mx.array(idx[:, k]), axis=axis) * mx.array(w[:, k]).astype(x.dtype).reshape(bshape)
        out = term if out is None else out + term
    return out


def resize(x: mx.array, size: tuple[int, int], mode: str = "linear", align_corners: bool = False) -> mx.array:
    """(B, H, W, C) -> (B, h, w, C). ``mode`` "linear" is torch's bilinear, "cubic" its bicubic."""
    x = resize_axis(x, size[0], 1, mode, align_corners)
    return resize_axis(x, size[1], 2, mode, align_corners)


# --------------------------------------------------------------------------------------------------------------
# Blocks shared by ViTDet and DINOv2.
# --------------------------------------------------------------------------------------------------------------


class Mlp(nn.Module):
    """Transformer MLP: fc1 -> exact (erf) GELU -> fc2. Same names as VitDetMlp and Dinov2MLP."""

    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, in_features)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


def interpolate_pos_grid(pos: mx.array, grid: tuple[int, int]) -> mx.array:
    """Bicubic-resize a square grid of position embeddings, in float32 like the references.

    pos: (N, C) with N a square number -> (grid_h, grid_w, C), in pos.dtype.
    """
    n, c = pos.shape
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"position embeddings must form a square grid, got {n}")
    g = pos.reshape(1, side, side, c)
    if (side, side) != tuple(grid):
        g = resize(g.astype(mx.float32), grid, mode="cubic", align_corners=False).astype(pos.dtype)
    return g[0]


# --------------------------------------------------------------------------------------------------------------
# PyTorch state dict -> MLX.
# --------------------------------------------------------------------------------------------------------------


def load_torch_state_dict(
    model: nn.Module,
    state_dict: Mapping[str, np.ndarray | mx.array],
    renames: Iterable[tuple[str, str]] = (),
    ignore: Iterable[str] = (),
) -> nn.Module:
    """Load a PyTorch (transformers) state dict into an MLX port with mirrored parameter names.

    ``renames`` are (regex, replacement) pairs applied to every key, for checkpoints saved with older module
    names. Keys matching any ``ignore`` regex (and BatchNorm's ``num_batches_tracked``) are dropped. Conv
    kernels are transposed by the type of the MLX module that owns them: Conv2d (O, I, kh, kw) -> (O, kh, kw, I),
    ConvTranspose2d (I, O, kh, kw) -> (O, kh, kw, I). Every model parameter must be provided, with its shape.
    """
    modules = dict(model.named_modules())
    ignore = [re.compile(p) for p in (*ignore, r"num_batches_tracked$")]
    renames = [(re.compile(p), r) for p, r in renames]
    expected = dict(nn.utils.tree_flatten(model.parameters()))
    weights = {}
    for key, value in state_dict.items():
        for pat, rep in renames:
            key = pat.sub(rep, key)
        if any(p.search(key) for p in ignore):
            continue
        value = value if isinstance(value, mx.array) else mx.array(np.asarray(value))
        owner = modules.get(key.rsplit(".", 1)[0])
        if key.endswith(".weight") and value.ndim == 4:
            if isinstance(owner, nn.ConvTranspose2d):
                value = value.transpose(1, 2, 3, 0)
            elif isinstance(owner, nn.Conv2d):
                value = value.transpose(0, 2, 3, 1)
        if key not in expected:
            raise KeyError(f"unexpected checkpoint key {key!r}")
        if tuple(value.shape) != tuple(expected[key].shape):
            raise ValueError(f"{key}: checkpoint shape {tuple(value.shape)} != model shape {tuple(expected[key].shape)}")
        weights[key] = value.astype(expected[key].dtype)
    missing = sorted(set(expected) - set(weights))
    if missing:
        raise KeyError(f"checkpoint is missing {len(missing)} parameters, e.g. {missing[:5]}")
    model.load_weights(list(weights.items()), strict=True)
    return model
