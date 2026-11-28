"""Image encoder: Hiera backbone (``Sam2HieraDetModel``) and FPN neck (``Sam2VisionNeck``), NHWC throughout."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import HieraConfig, VisionConfig
from .ops import FeedForward, attention, bicubic_matrix, max_pool2x, sine_position_embedding


class Sam2PatchEmbeddings(nn.Module):
    """Strided conv stem: (B, H, W, 3) -> (B, H/4, W/4, hidden_size)."""

    def __init__(self, cfg: HieraConfig):
        super().__init__()
        self.projection = nn.Conv2d(cfg.num_channels, cfg.hidden_size, kernel_size=tuple(cfg.patch_kernel_size),
                                    stride=tuple(cfg.patch_stride), padding=tuple(cfg.patch_padding))

    def __call__(self, pixel_values: mx.array) -> mx.array:
        return self.projection(pixel_values)


class Sam2MultiScaleAttention(nn.Module):
    """Multi-head attention whose queries are optionally max-pooled (stage transitions shrink the grid)."""

    def __init__(self, dim: int, dim_out: int, num_attention_heads: int, query_stride: tuple[int, int] | None):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.query_stride = query_stride
        self.scale = (dim_out // num_attention_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim_out * 3)
        self.proj = nn.Linear(dim_out, dim_out)

    def __call__(self, x: mx.array) -> mx.array:
        b, h, w, _ = x.shape
        nh = self.num_attention_heads
        qkv = self.qkv(x).reshape(b, h * w, 3, nh, -1)  # (B, HW, 3, nh, hd)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if self.query_stride:
            q = max_pool2x(q.reshape(b, h, w, -1), self.query_stride)
            h, w = q.shape[1:3]
            q = q.reshape(b, h * w, nh, -1)
        out = attention(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3), self.scale)
        return self.proj(out.transpose(0, 2, 1, 3).reshape(b, h, w, -1))


def window_partition(x: mx.array, ws: int) -> tuple[mx.array, tuple[int, int]]:
    """(B, H, W, C) -> (B * nWin, ws, ws, C), zero-padding H and W up to multiples of ``ws``."""
    b, h, w, c = x.shape
    ph, pw = (-h) % ws, (-w) % ws
    if ph or pw:
        x = mx.pad(x, [(0, 0), (0, ph), (0, pw), (0, 0)])
    hp, wp = h + ph, w + pw
    x = x.reshape(b, hp // ws, ws, wp // ws, ws, c).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws, ws, c), (hp, wp)


def window_unpartition(windows: mx.array, ws: int, pad_hw: tuple[int, int], hw: tuple[int, int]) -> mx.array:
    """Inverse of :func:`window_partition`, cropping the padding."""
    hp, wp = pad_hw
    b = windows.shape[0] // ((hp // ws) * (wp // ws))
    x = windows.reshape(b, hp // ws, wp // ws, ws, ws, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
    return x[:, : hw[0], : hw[1]]


class Sam2MultiScaleBlock(nn.Module):
    """Hiera block: (windowed) attention with optional query pooling, then an MLP; pre-norm residuals."""

    def __init__(self, cfg: HieraConfig, stage_idx: int, block_idx: int, total_block_idx: int):
        super().__init__()
        first = stage_idx > 0 and block_idx == 0
        self.dim = cfg.embed_dim_per_stage[stage_idx - 1] if first else cfg.embed_dim_per_stage[stage_idx]
        self.dim_out = cfg.embed_dim_per_stage[stage_idx]
        ws = cfg.window_size_per_stage[stage_idx - 1] if first else cfg.window_size_per_stage[stage_idx]
        self.window_size = 0 if total_block_idx in cfg.global_attention_blocks else ws
        pool = 0 < stage_idx <= cfg.num_query_pool_stages and block_idx == 0
        self.query_stride = tuple(cfg.query_stride) if pool else None
        self.layer_norm1 = nn.LayerNorm(self.dim, eps=cfg.layer_norm_eps)
        self.attn = Sam2MultiScaleAttention(self.dim, self.dim_out, cfg.num_attention_heads_per_stage[stage_idx],
                                            self.query_stride)
        self.layer_norm2 = nn.LayerNorm(self.dim_out, eps=cfg.layer_norm_eps)
        self.mlp = FeedForward(self.dim_out, int(self.dim_out * cfg.mlp_ratio), self.dim_out, 2, cfg.hidden_act)
        if self.dim != self.dim_out:
            self.proj = nn.Linear(self.dim, self.dim_out)

    def __call__(self, x: mx.array) -> mx.array:
        residual = x
        x = self.layer_norm1(x)
        if self.dim != self.dim_out:
            residual = self.proj(x)
            if self.query_stride:
                residual = max_pool2x(residual, self.query_stride)
        ws = self.window_size
        if ws > 0:
            hw = x.shape[1:3]
            x, pad_hw = window_partition(x, ws)
        x = self.attn(x)
        if self.query_stride:  # the grid shrank: recompute the window geometry at the pooled resolution
            ws = self.window_size // self.query_stride[0]
            hw = residual.shape[1:3]
            pad_hw = (hw[0] + (-hw[0]) % ws, hw[1] + (-hw[1]) % ws)
        if self.window_size > 0:
            x = window_unpartition(x, ws, pad_hw, hw)
        x = residual + x
        return x + self.mlp(self.layer_norm2(x))


class Sam2HieraDetModel(nn.Module):
    """Hiera backbone. Returns the output of each stage, NHWC, from stride 4 to stride 32."""

    def __init__(self, cfg: HieraConfig):
        super().__init__()
        self.patch_embed = Sam2PatchEmbeddings(cfg)
        # Stored channels-first as in the checkpoint: (1, C, bh, bw) and (1, C, ws0, ws0).
        self.pos_embed = mx.zeros((1, cfg.hidden_size, *cfg.window_positional_embedding_background_size))
        ws0 = cfg.window_size_per_stage[0]
        self.pos_embed_window = mx.zeros((1, cfg.hidden_size, ws0, ws0))
        self.stage_ends = [int(i) for i in np.cumsum(cfg.blocks_per_stage) - 1]
        self.blocks = []
        total = 0
        for s, n in enumerate(cfg.blocks_per_stage):
            for j in range(n):
                self.blocks.append(Sam2MultiScaleBlock(cfg, s, j, total))
                total += 1

    def _get_pos_embed(self, h: int, w: int) -> mx.array:
        """Bicubic-resized background embedding plus the tiled window embedding: (1, h, w, C)."""
        bg = self.pos_embed[0].astype(mx.float32)  # (C, bh, bw)
        wh = mx.array(bicubic_matrix(h, bg.shape[1]))
        ww = mx.array(bicubic_matrix(w, bg.shape[2]))
        pe = wh @ bg @ ww.T  # (C, h, w)
        win = self.pos_embed_window[0].astype(mx.float32)
        pe = pe + mx.tile(win, (1, h // win.shape[1], w // win.shape[2]))
        return pe.transpose(1, 2, 0)[None].astype(self.pos_embed.dtype)

    def __call__(self, pixel_values: mx.array) -> list[mx.array]:
        x = self.patch_embed(pixel_values)
        x = x + self._get_pos_embed(x.shape[1], x.shape[2])
        stages = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in self.stage_ends:
                stages.append(x)
        return stages


class Sam2VisionNeck(nn.Module):
    """FPN: 1x1 lateral convs to ``fpn_hidden_size`` with nearest-upsampled top-down sums on some levels."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.convs = [nn.Conv2d(c, cfg.fpn_hidden_size, cfg.fpn_kernel_size, cfg.fpn_stride, cfg.fpn_padding)
                      for c in cfg.backbone_channel_list]
        self.fpn_top_down_levels = list(cfg.fpn_top_down_levels)
        self.fpn_hidden_size = cfg.fpn_hidden_size

    def __call__(self, stages: list[mx.array]) -> tuple[list[mx.array], list[mx.array]]:
        """Stage outputs (high to low resolution) -> FPN maps and sine encodings, both low to high resolution."""
        feats, pos = [], []
        n = len(self.convs) - 1
        prev = None
        for i in range(n, -1, -1):
            lateral = self.convs[n - i](stages[i])
            if i not in self.fpn_top_down_levels or i == n:
                prev = lateral
            else:
                up = mx.repeat(mx.repeat(prev.astype(mx.float32), 2, axis=1), 2, axis=2).astype(lateral.dtype)
                prev = lateral + up
            feats.append(prev)
            pos.append(sine_position_embedding(prev.shape[1], prev.shape[2], self.fpn_hidden_size // 2, prev.dtype))
        return feats, pos


class Sam2VisionModel(nn.Module):
    """Backbone + neck. Returns ``num_feature_levels`` FPN maps from high to low resolution, with encodings."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.backbone = Sam2HieraDetModel(cfg.backbone_config)
        self.neck = Sam2VisionNeck(cfg)
        self.num_feature_levels = cfg.num_feature_levels

    def __call__(self, pixel_values: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        """(B, S, S, 3) normalised pixels -> ([(B, h_l, w_l, C)] * L, [(h_l, w_l, C)] * L), high to low resolution."""
        feats, pos = self.neck(self.backbone(pixel_values))
        k = self.num_feature_levels
        return feats[-k:][::-1], pos[-k:][::-1]
