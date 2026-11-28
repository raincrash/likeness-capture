"""Small tensor helpers shared by the SAM 2 modules.

Resampling is written as separable interpolation matrices that reproduce ``torch.nn.functional.interpolate``
(``align_corners=False``, no antialias) exactly, so resizing is two matmuls in MLX.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ACT = {"gelu": nn.gelu, "relu": nn.relu}


@lru_cache(maxsize=32)
def bilinear_matrix(n_out: int, n_in: int) -> np.ndarray:
    """(n_out, n_in) float32 weights of torch's 1-D bilinear resize (align_corners=False)."""
    scale = n_in / n_out
    src = np.maximum((np.arange(n_out) + 0.5) * scale - 0.5, 0.0)
    i0 = np.floor(src).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w1 = src - i0
    m = np.zeros((n_out, n_in), np.float64)
    np.add.at(m, (np.arange(n_out), i0), 1.0 - w1)
    np.add.at(m, (np.arange(n_out), i1), w1)
    return m.astype(np.float32)


@lru_cache(maxsize=8)
def bicubic_matrix(n_out: int, n_in: int, a: float = -0.75) -> np.ndarray:
    """(n_out, n_in) float32 weights of torch's 1-D bicubic resize (align_corners=False, border-clamped taps)."""
    scale = n_in / n_out
    src = (np.arange(n_out) + 0.5) * scale - 0.5  # bicubic does not clamp the source coordinate
    i = np.floor(src).astype(np.int64)
    t = src - i

    def near(x):  # |x| <= 1
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def far(x):  # 1 < |x| < 2
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    taps = [(i - 1, far(t + 1)), (i, near(t)), (i + 1, near(1 - t)), (i + 2, far(2 - t))]
    m = np.zeros((n_out, n_in), np.float64)
    for idx, w in taps:
        np.add.at(m, (np.arange(n_out), np.clip(idx, 0, n_in - 1)), w)
    return m.astype(np.float32)


def resize_hw(x: mx.array, size: tuple[int, int]) -> mx.array:
    """Bilinear resize of the last two axes of ``x`` to ``size`` (torch semantics, float32 math)."""
    wh = mx.array(bilinear_matrix(size[0], x.shape[-2]))
    ww = mx.array(bilinear_matrix(size[1], x.shape[-1]))
    return (wh @ x.astype(mx.float32) @ ww.T).astype(x.dtype)


def max_pool2x(x: mx.array, stride: tuple[int, int]) -> mx.array:
    """Non-overlapping max pool of an NHWC tensor (``nn.functional.max_pool2d``, ceil_mode=False)."""
    b, h, w, c = x.shape
    sh, sw = stride
    x = x[:, : h // sh * sh, : w // sw * sw]
    return x.reshape(b, h // sh, sh, w // sw, sw, c).max(axis=(2, 4))


@lru_cache(maxsize=16)
def _sine_np(h: int, w: int, num_feats: int, temperature: float) -> np.ndarray:
    eps, scale = 1e-6, 2 * math.pi
    y = np.arange(1, h + 1, dtype=np.float32)[:, None].repeat(w, 1)
    x = np.arange(1, w + 1, dtype=np.float32)[None, :].repeat(h, 0)
    y = y / (np.float32(h) + np.float32(eps)) * np.float32(scale)
    x = x / (np.float32(w) + np.float32(eps)) * np.float32(scale)
    dim_t = np.arange(num_feats, dtype=np.float32)
    dim_t = np.float32(temperature) ** (2 * np.floor(dim_t / 2) / num_feats)
    px, py = x[..., None] / dim_t, y[..., None] / dim_t
    px = np.stack([np.sin(px[..., 0::2]), np.cos(px[..., 1::2])], axis=-1).reshape(h, w, -1)
    py = np.stack([np.sin(py[..., 0::2]), np.cos(py[..., 1::2])], axis=-1).reshape(h, w, -1)
    return np.concatenate([py, px], axis=-1).astype(np.float32)


def sine_position_embedding(h: int, w: int, num_feats: int, dtype=mx.float32, temperature: float = 10000.0) -> mx.array:
    """Normalised 2-D sine embedding (``Sam2SinePositionEmbedding``, normalize=True): (h, w, 2 * num_feats)."""
    return mx.array(_sine_np(h, w, num_feats, temperature)).astype(dtype)


def sine_1d(pos: mx.array, dim: int, temperature: float = 10000.0) -> mx.array:
    """``get_1d_sine_pe``: (N,) positions -> (N, dim) as [sin | cos]."""
    pe_dim = dim // 2
    dim_t = mx.arange(pe_dim, dtype=mx.float32)
    dim_t = temperature ** (2 * (dim_t // 2) / pe_dim)
    pe = pos[:, None] / dim_t
    return mx.concatenate([mx.sin(pe), mx.cos(pe)], axis=-1)


def attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Softmax attention over (B, heads, N, D) tensors; the softmax runs in float32 as in the reference."""
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)


class FeedForward(nn.Module):
    """``Sam2FeedForward``: proj_in -> act -> [layers -> act]* -> proj_out (-> sigmoid)."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int,
                 activation: str = "relu", sigmoid_output: bool = False):
        super().__init__()
        self.proj_in = nn.Linear(input_dim, hidden_dim)
        self.layers = [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 2)]
        self.proj_out = nn.Linear(hidden_dim, output_dim)
        self._act = ACT[activation]
        self._sigmoid = sigmoid_output

    def __call__(self, x: mx.array) -> mx.array:
        x = self._act(self.proj_in(x))
        for layer in self.layers:
            x = self._act(layer(x))
        x = self.proj_out(x)
        return mx.sigmoid(x) if self._sigmoid else x
