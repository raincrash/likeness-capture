"""Video memory: memory attention (``Sam2VideoMemoryAttention``) and memory encoder (``Sam2VideoMemoryEncoder``)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import Sam2Config
from .ops import ACT, attention, sine_position_embedding


def axial_rope(cfg: Sam2Config) -> tuple[mx.array, mx.array]:
    """``Sam2VideoVisionRotaryEmbedding``: cos, sin of shape (h*w, head_dim) for the rope_feat_sizes grid.

    Frequencies for x come first, then y, each repeated twice (pairs of channels rotate together).
    """
    dim = cfg.memory_attention_hidden_size // (cfg.memory_attention_downsample_rate
                                               * cfg.memory_attention_num_attention_heads)
    half = dim // 2
    inv_freq = (1.0 / (np.float32(cfg.memory_attention_rope_theta)
                       ** (np.arange(0, half, 2, dtype=np.float32) / np.float32(half)))).astype(np.float32)
    end_x, end_y = cfg.memory_attention_rope_feat_sizes
    t = np.arange(end_x * end_y)
    x, y = (t % end_x).astype(np.float32), (t // end_x).astype(np.float32)
    freqs = np.concatenate([x[:, None] * inv_freq, y[:, None] * inv_freq], axis=-1)  # (N, dim/2)
    freqs = np.repeat(freqs, 2, axis=-1)  # (N, dim)
    return mx.array(np.cos(freqs)), mx.array(np.sin(freqs))


def _rotate_pairwise(x: mx.array) -> mx.array:
    x = x.reshape(*x.shape[:-1], -1, 2)
    return mx.stack([-x[..., 1], x[..., 0]], axis=-1).reshape(*x.shape[:-2], -1)


def apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array, num_k_exclude_rope: int,
               repeat_freqs_k: bool) -> tuple[mx.array, mx.array]:
    """Rotate q (B, h, Nq, D) and the first Nk - num_k_exclude_rope keys; float32 math like the reference."""
    nk = k.shape[-2] - num_k_exclude_rope
    k_rot, k_pass = k[..., :nk, :], k[..., nk:, :]
    qf = q.astype(mx.float32)
    q_out = (qf * cos + _rotate_pairwise(qf) * sin).astype(q.dtype)
    if nk == 0:
        return q_out, k
    if repeat_freqs_k and nk != q.shape[-2]:
        r = nk // q.shape[-2]
        cos, sin = mx.tile(cos, (r, 1)), mx.tile(sin, (r, 1))
    kf = k_rot.astype(mx.float32)
    k_out = (kf * cos + _rotate_pairwise(kf) * sin).astype(k.dtype)
    return q_out, mx.concatenate([k_out, k_pass], axis=-2)


class Sam2VideoRoPEAttention(nn.Module):
    """Attention with 2-D axial rotary encoding on queries and (spatial) keys."""

    def __init__(self, cfg: Sam2Config, kv_in_dim: int | None = None, rope_k_repeat: bool = False):
        super().__init__()
        c = cfg.memory_attention_hidden_size
        inner = c // cfg.memory_attention_downsample_rate
        self.num_attention_heads = cfg.memory_attention_num_attention_heads
        self.scale = (inner // self.num_attention_heads) ** -0.5
        kv = kv_in_dim or c
        self.q_proj = nn.Linear(c, inner)
        self.k_proj = nn.Linear(kv, inner)
        self.v_proj = nn.Linear(kv, inner)
        self.o_proj = nn.Linear(inner, c)
        self.rope_k_repeat = rope_k_repeat

    def __call__(self, query, key, value, rope: tuple[mx.array, mx.array], num_k_exclude_rope: int = 0):
        """(B, Nq, C), (B, Nk, Ckv), (B, Nk, Ckv) -> (B, Nq, C)."""
        b, nh = query.shape[0], self.num_attention_heads

        def heads(x):
            return x.reshape(b, x.shape[1], nh, -1).transpose(0, 2, 1, 3)

        q, k, v = heads(self.q_proj(query)), heads(self.k_proj(key)), heads(self.v_proj(value))
        q, k = apply_rope(q, k, *rope, num_k_exclude_rope=num_k_exclude_rope, repeat_freqs_k=self.rope_k_repeat)
        out = attention(q, k, v, self.scale)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, query.shape[1], -1))


class Sam2VideoMemoryAttentionLayer(nn.Module):
    """Pre-norm self-attention, cross-attention to memories, then an MLP."""

    def __init__(self, cfg: Sam2Config):
        super().__init__()
        c = cfg.memory_attention_hidden_size
        self.self_attn = Sam2VideoRoPEAttention(cfg)
        self.cross_attn_image = Sam2VideoRoPEAttention(cfg, kv_in_dim=cfg.memory_encoder_output_channels,
                                                       rope_k_repeat=True)
        self.linear1 = nn.Linear(c, cfg.memory_attention_feed_forward_hidden_size)
        self.linear2 = nn.Linear(cfg.memory_attention_feed_forward_hidden_size, c)
        self.layer_norm1 = nn.LayerNorm(c)
        self.layer_norm2 = nn.LayerNorm(c)
        self.layer_norm3 = nn.LayerNorm(c)
        self._act = ACT[cfg.memory_attention_feed_forward_hidden_act]

    def __call__(self, queries, keys, key_pe, rope, num_k_exclude_rope: int):
        q = self.layer_norm1(queries)
        queries = queries + self.self_attn(q, q, q, rope)
        q = self.layer_norm2(queries)
        queries = queries + self.cross_attn_image(q, keys + key_pe, keys, rope, num_k_exclude_rope)
        q = self.layer_norm3(queries)
        return queries + self.linear2(self._act(self.linear1(q)))


class Sam2VideoMemoryAttention(nn.Module):
    """Conditions the current frame's top-level features on the memory bank."""

    def __init__(self, cfg: Sam2Config):
        super().__init__()
        self.layers = [Sam2VideoMemoryAttentionLayer(cfg) for _ in range(cfg.memory_attention_num_layers)]
        self.layer_norm = nn.LayerNorm(cfg.memory_attention_hidden_size)
        self._rope = axial_rope(cfg)

    def __call__(self, current_vision_features: mx.array, current_vision_position_embeddings: mx.array,
                 memory: mx.array, memory_position_embeddings: mx.array, num_object_pointer_tokens: int) -> mx.array:
        """features (B, HW, C), pos (B, HW, C), memory (B, M, Cm), memory pos (B, M, Cm) -> (B, HW, C)."""
        x = current_vision_features + 0.1 * current_vision_position_embeddings
        for layer in self.layers:
            x = layer(x, memory, memory_position_embeddings, self._rope, num_object_pointer_tokens)
        return self.layer_norm(x)


class Sam2VideoMemoryFuserCXBlock(nn.Module):
    """ConvNeXt block: depthwise 7x7, LayerNorm, pointwise MLP, layer scale, residual."""

    def __init__(self, cfg: Sam2Config):
        super().__init__()
        c = cfg.memory_fuser_embed_dim
        self.depthwise_conv = nn.Conv2d(c, c, cfg.memory_fuser_kernel_size, padding=cfg.memory_fuser_padding, groups=c)
        self.layer_norm = nn.LayerNorm(c, eps=1e-6)
        self.pointwise_conv1 = nn.Linear(c, cfg.memory_fuser_intermediate_dim)
        self.pointwise_conv2 = nn.Linear(cfg.memory_fuser_intermediate_dim, c)
        self.scale = mx.zeros((c,))

    def __call__(self, x: mx.array) -> mx.array:
        y = self.layer_norm(self.depthwise_conv(x))
        y = self.pointwise_conv2(nn.gelu(self.pointwise_conv1(y)))
        return x + self.scale * y


class Sam2VideoMemoryFuser(nn.Module):
    def __init__(self, cfg: Sam2Config):
        super().__init__()
        self.layers = [Sam2VideoMemoryFuserCXBlock(cfg) for _ in range(cfg.memory_fuser_num_layers)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


class Sam2VideoMaskDownSamplerLayer(nn.Module):
    def __init__(self, cfg: Sam2Config, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, cfg.mask_downsampler_kernel_size, stride=cfg.mask_downsampler_stride,
                              padding=cfg.mask_downsampler_padding)
        self.layer_norm = nn.LayerNorm(cout, eps=1e-6)

    def __call__(self, x: mx.array) -> mx.array:
        return nn.gelu(self.layer_norm(self.conv(x)))


class Sam2VideoMaskDownSampler(nn.Module):
    """Strided convs taking a (B, S, S, 1) mask to (B, S/16, S/16, embed_dim), channels x4 per stride-2 step."""

    def __init__(self, cfg: Sam2Config):
        super().__init__()
        n = int(math.log2(cfg.mask_downsampler_total_stride) // math.log2(cfg.mask_downsampler_stride))
        self.layers = []
        cin = cout = 1
        for _ in range(n):
            cout = cin * cfg.mask_downsampler_stride ** 2
            self.layers.append(Sam2VideoMaskDownSamplerLayer(cfg, cin, cout))
            cin = cout
        self.final_conv = nn.Conv2d(cout, cfg.mask_downsampler_embed_dim, kernel_size=1)

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return self.final_conv(x)


class Sam2VideoMemoryEncoder(nn.Module):
    """Fuses top-level image features with the predicted mask into a (h, w, 64) memory and its sine encoding."""

    def __init__(self, cfg: Sam2Config):
        super().__init__()
        c, out = cfg.memory_encoder_hidden_size, cfg.memory_encoder_output_channels
        self.mask_downsampler = Sam2VideoMaskDownSampler(cfg)
        self.feature_projection = nn.Conv2d(c, c, kernel_size=1)
        self.memory_fuser = Sam2VideoMemoryFuser(cfg)
        self.projection = nn.Conv2d(c, out, kernel_size=1)
        self.output_channels = out

    def __call__(self, vision_features: mx.array, masks: mx.array) -> tuple[mx.array, mx.array]:
        """features (B, h, w, C), mask logits-scale input (B, S, S, 1) -> memory (B, h, w, Cm), pos (h, w, Cm)."""
        x = self.feature_projection(vision_features) + self.mask_downsampler(masks)
        x = self.projection(self.memory_fuser(x))
        return x, sine_position_embedding(x.shape[1], x.shape[2], self.output_channels // 2, x.dtype)
