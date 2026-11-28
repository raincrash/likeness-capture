"""ViTMatte (Yao et al. 2024, "ViTMatte: Boosting image matting with pretrained plain vision transformers") in MLX.

Mirrors ``transformers.VitMatteForImageMatting`` with a ``VitDetBackbone``; module and parameter names match the
transformers state dict, so conversion is a 1:1 name mapping (see ``convert.py``). Everything is NHWC.

    pixel_values (B, H, W, 4)  RGB normalised to [-1, 1] + trimap in {0, 0.5, 1}; H, W multiples of 32
      backbone: ViTDet, patch 16, windowed + global attention with decomposed relative positions
        -> features (B, H/16, W/16, hidden_size)
      decoder: ConvStream on pixel_values (B, H/2^i, W/2^i, c_i) fused with upsampled features
        -> alphas (B, H, W, 1) in [0, 1]
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common import Mlp, interpolate_pos_grid, resize, resize_axis


def _pair(v) -> tuple[int, int]:
    return tuple(v) if isinstance(v, (list, tuple)) else (v, v)


@dataclass
class VitDetConfig:
    """Fields and defaults of ``transformers.VitDetConfig`` that inference needs."""

    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    mlp_ratio: int = 4
    layer_norm_eps: float = 1e-6
    image_size: int | list[int] = 224  # sets the size of the global-attention relative position tables
    pretrain_image_size: int | list[int] = 224  # sets the size of the absolute position grid
    patch_size: int | list[int] = 16
    num_channels: int = 3
    qkv_bias: bool = True
    window_block_indices: list[int] = field(default_factory=list)
    residual_block_indices: list[int] = field(default_factory=list)
    use_absolute_position_embeddings: bool = True
    use_relative_position_embeddings: bool = False
    window_size: int = 0
    hidden_act: str = "gelu"

    @classmethod
    def from_dict(cls, d: dict) -> "VitDetConfig":
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


@dataclass
class VitMatteConfig:
    """Fields and defaults of ``transformers.VitMatteConfig``."""

    backbone_config: VitDetConfig = field(default_factory=VitDetConfig)
    hidden_size: int = 384
    batch_norm_eps: float = 1e-5
    convstream_hidden_sizes: list[int] = field(default_factory=lambda: [48, 96, 192])
    fusion_hidden_sizes: list[int] = field(default_factory=lambda: [256, 128, 64, 32])

    @classmethod
    def from_dict(cls, d: dict) -> "VitMatteConfig":
        """From a transformers ``config.json`` (absent keys take the transformers defaults)."""
        kw = {f.name: d[f.name] for f in fields(cls) if f.name in d and f.name != "backbone_config"}
        return cls(backbone_config=VitDetConfig.from_dict(d.get("backbone_config") or {}), **kw)


# hustvl/vitmatte-small-composition-1k. The loader reads the checkpoint's config.json; this preset is for
# benchmarks and documentation.
VITMATTE_SMALL_CONFIG = VitMatteConfig(
    backbone_config=VitDetConfig(
        hidden_size=384, num_hidden_layers=12, num_attention_heads=6, num_channels=4, image_size=512,
        pretrain_image_size=224, patch_size=16, window_size=14, window_block_indices=[0, 1, 3, 4, 6, 7, 9, 10],
        residual_block_indices=[2, 5, 8, 11], use_relative_position_embeddings=True,
    ),
    hidden_size=384,
)


# --------------------------------------------------------------------------------------------------------------
# Backbone (ViTDet)
# --------------------------------------------------------------------------------------------------------------


class VitDetEmbeddings(nn.Module):
    """Patch projection plus absolute position embeddings, bicubically resized to the input's patch grid."""

    def __init__(self, config: VitDetConfig):
        super().__init__()
        ph, pw = _pair(config.patch_size)
        ih, iw = _pair(config.pretrain_image_size)
        self.projection = nn.Conv2d(config.num_channels, config.hidden_size, kernel_size=(ph, pw), stride=(ph, pw))
        if config.use_absolute_position_embeddings:
            # (1, 1 + N, C): slot 0 is a (pretraining) cls token position, unused here.
            self.position_embeddings = mx.zeros((1, (ih // ph) * (iw // pw) + 1, config.hidden_size))

    def __call__(self, pixel_values: mx.array) -> mx.array:
        x = self.projection(pixel_values)  # (B, h, w, C)
        if "position_embeddings" in self:
            x = x + interpolate_pos_grid(self.position_embeddings[0, 1:], x.shape[1:3])[None]
        return x


def _rel_pos_index(q_size: int, k_size: int) -> np.ndarray:
    """Index into a relative-position table for every (query, key) pair: (q_size, k_size) int32."""
    q = np.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k = np.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    return ((q - k) + (k_size - 1) * max(q_size / k_size, 1.0)).astype(np.int32)


def get_rel_pos(q_size: int, k_size: int, rel_pos: mx.array) -> mx.array:
    """Relative position embeddings for a q_size x k_size attention: (L, D) -> (q_size, k_size, D).

    The table is linearly resized to 2 * max(q_size, k_size) - 1 entries if the attention is larger (or
    smaller) than the one it was trained for.
    """
    max_rel_dist = 2 * max(q_size, k_size) - 1
    rel_pos = resize_axis(rel_pos, max_rel_dist, axis=0, mode="linear", align_corners=False)
    return rel_pos[mx.array(_rel_pos_index(q_size, k_size))]


def decomposed_relative_positions(queries: mx.array, rel_pos_h: mx.array, rel_pos_w: mx.array, size) -> mx.array:
    """Additive attention bias of MViTv2's decomposed relative positions (queries and keys share one grid).

    queries: (B, h, w, D), *unscaled* -> bias (B, h*w, h*w) with bias[(i, j), (k, l)] = q_ij . (Rh[i,k] + Rw[j,l]).
    """
    h, w = size
    rh = get_rel_pos(h, h, rel_pos_h)  # (h, h, D)
    rw = get_rel_pos(w, w, rel_pos_w)  # (w, w, D)
    rel_h = mx.einsum("bhwc,hkc->bhwk", queries, rh)  # (B, h, w, kh)
    rel_w = mx.einsum("bhwc,wkc->bhwk", queries, rw)  # (B, h, w, kw)
    bias = rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]  # (B, h, w, kh, kw)
    return bias.reshape(queries.shape[0], h * w, h * w)


class VitDetAttention(nn.Module):
    """Multi-head self-attention over a (h, w) token grid, with optional decomposed relative positions."""

    def __init__(self, config: VitDetConfig, input_size: tuple[int, int]):
        super().__init__()
        dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=config.qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_relative_position_embeddings = config.use_relative_position_embeddings
        if self.use_relative_position_embeddings:
            self.rel_pos_h = mx.zeros((2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = mx.zeros((2 * input_size[1] - 1, head_dim))

    def __call__(self, x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        nh = self.num_heads
        qkv = self.qkv(x).reshape(b, h * w, 3, nh, c // nh).transpose(2, 0, 3, 1, 4)  # (3, B, nh, L, D)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = None
        if self.use_relative_position_embeddings:
            bias = decomposed_relative_positions(
                q.reshape(b * nh, h, w, -1), self.rel_pos_h, self.rel_pos_w, (h, w)
            ).reshape(b, nh, h * w, h * w)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=bias)  # (B, nh, L, D)
        out = out.transpose(0, 2, 1, 3).reshape(b, h, w, c)
        return self.proj(out)


class VitDetResBottleneckBlock(nn.Module):
    """x + LN(conv1x1(GELU(LN(conv3x3(GELU(LN(conv1x1(x)))))))), the conv block after some ViTDet layers."""

    def __init__(self, config: VitDetConfig, channels: int, bottleneck: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, bottleneck, 1, bias=False)
        self.norm1 = nn.LayerNorm(bottleneck, eps=1e-6)  # VitDetLayerNorm: LN over channels
        self.conv2 = nn.Conv2d(bottleneck, bottleneck, 3, padding=1, bias=False)
        self.norm2 = nn.LayerNorm(bottleneck, eps=1e-6)
        self.conv3 = nn.Conv2d(bottleneck, channels, 1, bias=False)
        self.norm3 = nn.LayerNorm(channels, eps=1e-6)

    def __call__(self, x: mx.array) -> mx.array:
        out = nn.gelu(self.norm1(self.conv1(x)))
        out = nn.gelu(self.norm2(self.conv2(out)))
        out = self.norm3(self.conv3(out))
        return x + out


def window_partition(x: mx.array, window: int) -> tuple[mx.array, tuple[int, int]]:
    """(B, H, W, C) -> (B * nH * nW, window, window, C), zero-padding H and W up to multiples of window."""
    b, h, w, c = x.shape
    ph, pw = (-h) % window, (-w) % window
    if ph or pw:
        x = mx.pad(x, [(0, 0), (0, ph), (0, pw), (0, 0)])
    hp, wp = h + ph, w + pw
    x = x.reshape(b, hp // window, window, wp // window, window, c).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, window, window, c), (hp, wp)


def window_unpartition(windows: mx.array, window: int, padded: tuple[int, int], size: tuple[int, int]) -> mx.array:
    """Inverse of :func:`window_partition`: (B * nH * nW, window, window, C) -> (B, H, W, C)."""
    hp, wp = padded
    nh, nw = hp // window, wp // window
    b = windows.shape[0] // (nh * nw)
    x = windows.reshape(b, nh, nw, window, window, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
    return x[:, : size[0], : size[1], :]


class VitDetLayer(nn.Module):
    """Pre-norm transformer block; attention is windowed when window_size > 0, else global."""

    def __init__(self, config: VitDetConfig, window_size: int = 0, use_residual_block: bool = False):
        super().__init__()
        dim = config.hidden_size
        ih, iw = _pair(config.image_size)
        ph, pw = _pair(config.patch_size)
        input_size = (ih // ph, iw // pw) if window_size == 0 else (window_size, window_size)
        self.norm1 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.attention = VitDetAttention(config, input_size=input_size)
        self.norm2 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.mlp = Mlp(dim, int(dim * config.mlp_ratio))
        self.window_size = window_size
        if use_residual_block:
            self.residual = VitDetResBottleneckBlock(config, dim, dim // 2)

    def __call__(self, x: mx.array) -> mx.array:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            size = x.shape[1:3]
            x, padded = window_partition(x, self.window_size)
            x = window_unpartition(self.attention(x), self.window_size, padded, size)
        else:
            x = self.attention(x)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        if "residual" in self:
            x = self.residual(x)
        return x


class VitDetEncoder(nn.Module):
    def __init__(self, config: VitDetConfig):
        super().__init__()
        self.layer = [
            VitDetLayer(
                config,
                window_size=config.window_size if i in config.window_block_indices else 0,
                use_residual_block=i in config.residual_block_indices,
            )
            for i in range(config.num_hidden_layers)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layer:
            x = layer(x)
        return x


class VitDetBackbone(nn.Module):
    """(B, H, W, num_channels) -> last-layer feature map (B, H/16, W/16, hidden_size)."""

    def __init__(self, config: VitDetConfig):
        super().__init__()
        self.embeddings = VitDetEmbeddings(config)
        self.encoder = VitDetEncoder(config)

    def __call__(self, pixel_values: mx.array) -> mx.array:
        return self.encoder(self.embeddings(pixel_values))


# --------------------------------------------------------------------------------------------------------------
# Detail capture decoder
# --------------------------------------------------------------------------------------------------------------


class VitMatteBasicConv3x3(nn.Module):
    """Conv3x3 (no bias) -> BatchNorm (inference statistics) -> ReLU."""

    def __init__(self, config: VitMatteConfig, in_channels: int, out_channels: int, stride: int = 2, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=padding, bias=False)
        self.batch_norm = nn.BatchNorm(out_channels, eps=config.batch_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        return nn.relu(self.batch_norm(self.conv(x)))


class VitMatteConvStream(nn.Module):
    """Stride-2 convs on the raw input: detail maps [input, /2, /4, /8, ...]."""

    def __init__(self, config: VitMatteConfig):
        super().__init__()
        chans = [config.backbone_config.num_channels, *config.convstream_hidden_sizes]
        self.convs = [VitMatteBasicConv3x3(config, chans[i], chans[i + 1]) for i in range(len(chans) - 1)]

    def __call__(self, pixel_values: mx.array) -> list[mx.array]:
        maps = [pixel_values]
        for conv in self.convs:
            maps.append(conv(maps[-1]))
        return maps


class VitMatteFusionBlock(nn.Module):
    """Upsample features 2x (bilinear), concatenate [detail, features] along channels, Conv3x3-BN-ReLU."""

    def __init__(self, config: VitMatteConfig, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = VitMatteBasicConv3x3(config, in_channels, out_channels, stride=1, padding=1)

    def __call__(self, features: mx.array, detail: mx.array) -> mx.array:
        h, w = features.shape[1:3]
        up = resize(features, (2 * h, 2 * w), mode="linear", align_corners=False)
        return self.conv(mx.concatenate([detail, up], axis=-1))


class VitMatteHead(nn.Module):
    """Conv3x3 -> BN -> ReLU -> Conv1x1 to one alpha logit. ``matting_convs`` indices match nn.Sequential."""

    def __init__(self, config: VitMatteConfig):
        super().__init__()
        mid = 16
        self.matting_convs = [
            nn.Conv2d(config.fusion_hidden_sizes[-1], mid, 3, padding=1),
            nn.BatchNorm(mid),
            nn.ReLU(),
            nn.Conv2d(mid, 1, 1),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.matting_convs:
            x = layer(x)
        return x


class VitMatteDetailCaptureModule(nn.Module):
    def __init__(self, config: VitMatteConfig):
        super().__init__()
        if len(config.fusion_hidden_sizes) != len(config.convstream_hidden_sizes) + 1:
            raise ValueError("len(fusion_hidden_sizes) must be len(convstream_hidden_sizes) + 1")
        self.convstream = VitMatteConvStream(config)
        conv_chans = [config.backbone_config.num_channels, *config.convstream_hidden_sizes]
        fusion = [config.hidden_size, *config.fusion_hidden_sizes]
        self.fusion_blocks = [
            VitMatteFusionBlock(config, fusion[i] + conv_chans[-(i + 1)], fusion[i + 1]) for i in range(len(fusion) - 1)
        ]
        self.matting_head = VitMatteHead(config)

    def logits(self, features: mx.array, pixel_values: mx.array) -> mx.array:
        """Alpha before the sigmoid: (B, H, W, 1)."""
        detail = self.convstream(pixel_values)
        n = len(self.fusion_blocks)
        for i, block in enumerate(self.fusion_blocks):
            features = block(features, detail[n - i - 1])  # coarsest detail map first
        return self.matting_head(features)

    def __call__(self, features: mx.array, pixel_values: mx.array) -> mx.array:
        return mx.sigmoid(self.logits(features, pixel_values))


class VitMatteForImageMatting(nn.Module):
    """pixel_values (B, H, W, 4) -> alphas (B, H, W, 1). H and W must be multiples of 32 (see ``preprocess``)."""

    def __init__(self, config: VitMatteConfig):
        super().__init__()
        self.config = config
        self.backbone = VitDetBackbone(config.backbone_config)
        self.decoder = VitMatteDetailCaptureModule(config)
        self.eval()

    def __call__(self, pixel_values: mx.array) -> mx.array:
        features = self.backbone(pixel_values)
        return self.decoder(features, pixel_values)
