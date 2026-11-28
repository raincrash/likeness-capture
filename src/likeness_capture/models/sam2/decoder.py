"""Prompt encoder (``Sam2PromptEncoder``) and mask decoder (``Sam2MaskDecoder``).

The reference carries a "point batch" axis (several prompts per image). This port runs one prompt set per batch
element, so tensors are (B, tokens, C) rather than (B, P, tokens, C).
Mask prompts (``mask_embed``) are not ported: the pipeline only prompts with points and boxes.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .config import MaskDecoderConfig, PromptEncoderConfig
from .ops import FeedForward, attention


class Sam2PositionalEmbedding(nn.Module):
    """Random Fourier features of (x, y) in [0, 1]: (..., 2) -> (..., hidden_size)."""

    def __init__(self, cfg: PromptEncoderConfig):
        super().__init__()
        self.positional_embedding = mx.zeros((2, cfg.hidden_size // 2))

    def __call__(self, coords: mx.array) -> mx.array:
        c = (2 * coords - 1).astype(self.positional_embedding.dtype) @ self.positional_embedding
        c = 2 * math.pi * c
        return mx.concatenate([mx.sin(c), mx.cos(c)], axis=-1)


class Sam2PromptEncoder(nn.Module):
    """Embeds points and boxes as sparse tokens; the dense embedding is the learned "no mask" vector."""

    def __init__(self, cfg: PromptEncoderConfig):
        super().__init__()
        self.shared_embedding = Sam2PositionalEmbedding(cfg)
        self.no_mask_embed = nn.Embedding(1, cfg.hidden_size)
        self.point_embed = nn.Embedding(cfg.num_point_embeddings, cfg.hidden_size)
        self.not_a_point_embed = nn.Embedding(1, cfg.hidden_size)
        self.input_image_size = cfg.image_size
        n = cfg.image_size // cfg.patch_size
        self.image_embedding_size = (n, n)

    def _embed_points(self, points: mx.array, labels: mx.array, pad: bool) -> mx.array:
        """points (B, N, 2) in input pixels, labels (B, N) int -> (B, N[+1], C)."""
        points = points + 0.5  # pixel centres
        if pad:
            points = mx.concatenate([points, mx.zeros((points.shape[0], 1, 2), points.dtype)], axis=1)
            labels = mx.concatenate([labels, -mx.ones((labels.shape[0], 1), labels.dtype)], axis=1)
        emb = self.shared_embedding(points / self.input_image_size)
        lab = labels[..., None]
        emb = mx.where(lab == -1, self.not_a_point_embed.weight, emb)
        emb = mx.where(lab != -10, emb, mx.zeros_like(emb))
        return emb + self.point_embed(mx.maximum(labels, 0)) * (lab >= 0).astype(emb.dtype)

    def _embed_boxes(self, boxes: mx.array) -> mx.array:
        """boxes (B, 4) as x0, y0, x1, y1 -> (B, 3, C): two corners plus a not-a-point pad token."""
        corners = (boxes + 0.5).reshape(-1, 2, 2) / self.input_image_size
        emb = self.shared_embedding(corners)
        w = self.point_embed.weight
        pad = mx.broadcast_to(self.not_a_point_embed.weight, (emb.shape[0], 1, emb.shape[-1]))
        return mx.concatenate([emb[:, :1] + w[2], emb[:, 1:2] + w[3], pad], axis=1)

    def __call__(self, points: mx.array | None, labels: mx.array | None, boxes: mx.array | None,
                 batch_size: int) -> tuple[mx.array, mx.array]:
        """-> sparse (B, N, C), dense (B, h, w, C)."""
        sparse = []
        if points is not None:
            sparse.append(self._embed_points(points, labels, pad=boxes is None))
        if boxes is not None:
            sparse.append(self._embed_boxes(boxes))
        sparse = mx.concatenate(sparse, axis=1)
        h, w = self.image_embedding_size
        dense = mx.broadcast_to(self.no_mask_embed.weight.reshape(1, 1, 1, -1), (batch_size, h, w, sparse.shape[-1]))
        return sparse, dense


class Sam2Attention(nn.Module):
    """Attention with an optionally down-projected inner width (``attention_downsample_rate``)."""

    def __init__(self, cfg: MaskDecoderConfig, downsample_rate: int | None = None):
        super().__init__()
        rate = cfg.attention_downsample_rate if downsample_rate is None else downsample_rate
        inner = cfg.hidden_size // rate
        self.num_attention_heads = cfg.num_attention_heads
        self.scale = (inner // cfg.num_attention_heads) ** -0.5
        self.q_proj = nn.Linear(cfg.hidden_size, inner)
        self.k_proj = nn.Linear(cfg.hidden_size, inner)
        self.v_proj = nn.Linear(cfg.hidden_size, inner)
        self.o_proj = nn.Linear(inner, cfg.hidden_size)

    def __call__(self, query: mx.array, key: mx.array, value: mx.array) -> mx.array:
        """(B, Nq, C), (B, Nk, C), (B, Nk, C) -> (B, Nq, C)."""
        b, nh = query.shape[0], self.num_attention_heads

        def heads(x):
            return x.reshape(b, x.shape[1], nh, -1).transpose(0, 2, 1, 3)

        out = attention(heads(self.q_proj(query)), heads(self.k_proj(key)), heads(self.v_proj(value)), self.scale)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, query.shape[1], -1))


class Sam2TwoWayAttentionBlock(nn.Module):
    """Token self-attention, token->image cross-attention, token MLP, image->token cross-attention."""

    def __init__(self, cfg: MaskDecoderConfig, skip_first_layer_pe: bool):
        super().__init__()
        c = cfg.hidden_size
        self.self_attn = Sam2Attention(cfg, downsample_rate=1)
        self.layer_norm1 = nn.LayerNorm(c)
        self.cross_attn_token_to_image = Sam2Attention(cfg)
        self.layer_norm2 = nn.LayerNorm(c)
        self.mlp = FeedForward(c, cfg.mlp_dim, c, cfg.num_hidden_layers)
        self.layer_norm3 = nn.LayerNorm(c)
        self.layer_norm4 = nn.LayerNorm(c)
        self.cross_attn_image_to_token = Sam2Attention(cfg)
        self.skip_first_layer_pe = skip_first_layer_pe

    def __call__(self, queries, keys, query_pe, key_pe):
        if self.skip_first_layer_pe:
            queries = self.self_attn(queries, queries, queries)
        else:
            q = queries + query_pe
            queries = queries + self.self_attn(q, q, queries)
        queries = self.layer_norm1(queries)
        q, k = queries + query_pe, keys + key_pe
        queries = self.layer_norm2(queries + self.cross_attn_token_to_image(q, k, keys))
        queries = self.layer_norm3(queries + self.mlp(queries))
        q, k = queries + query_pe, keys + key_pe
        keys = self.layer_norm4(keys + self.cross_attn_image_to_token(k, q, queries))
        return queries, keys


class Sam2TwoWayTransformer(nn.Module):
    def __init__(self, cfg: MaskDecoderConfig):
        super().__init__()
        self.layers = [Sam2TwoWayAttentionBlock(cfg, skip_first_layer_pe=i == 0) for i in range(cfg.num_hidden_layers)]
        self.final_attn_token_to_image = Sam2Attention(cfg)
        self.layer_norm_final_attn = nn.LayerNorm(cfg.hidden_size)

    def __call__(self, point_embeddings, image_embeddings, image_pe):
        """tokens (B, T, C), image (B, HW, C), image pe (B, HW, C) -> (tokens, image)."""
        queries, keys = point_embeddings, image_embeddings
        for layer in self.layers:
            queries, keys = layer(queries, keys, point_embeddings, image_pe)
        attn = self.final_attn_token_to_image(queries + point_embeddings, keys + image_pe, keys)
        return self.layer_norm_final_attn(queries + attn), keys


class Sam2MaskDecoder(nn.Module):
    """Two-way transformer over prompt tokens and image features, then a hypernetwork mask head."""

    def __init__(self, cfg: MaskDecoderConfig):
        super().__init__()
        c = cfg.hidden_size
        self.cfg = cfg
        self.num_mask_tokens = cfg.num_multimask_outputs + 1
        self.iou_token = nn.Embedding(1, c)
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, c)
        self.obj_score_token = nn.Embedding(1, c)
        self.transformer = Sam2TwoWayTransformer(cfg)
        self.upscale_conv1 = nn.ConvTranspose2d(c, c // 4, kernel_size=2, stride=2)
        self.upscale_conv2 = nn.ConvTranspose2d(c // 4, c // 8, kernel_size=2, stride=2)
        self.upscale_layer_norm = nn.LayerNorm(c // 4, eps=1e-6)
        self.output_hypernetworks_mlps = [FeedForward(c, c, c // 8, 3) for _ in range(self.num_mask_tokens)]
        self.iou_prediction_head = FeedForward(c, cfg.iou_head_hidden_dim, self.num_mask_tokens, cfg.iou_head_depth,
                                               sigmoid_output=True)
        self.conv_s0 = nn.Conv2d(c, c // 8, kernel_size=1)
        self.conv_s1 = nn.Conv2d(c, c // 4, kernel_size=1)
        self.pred_obj_score_head = FeedForward(c, c, 1, 3)

    def __call__(self, image_embeddings: mx.array, image_pe: mx.array, sparse: mx.array, dense: mx.array,
                 multimask_output: bool, high_res_features: list[mx.array]):
        """
        image_embeddings (B, h, w, C), image_pe (1, h, w, C), sparse (B, N, C), dense (B, h, w, C),
        high_res_features [(B, 4h, 4w, C/8), (B, 2h, 2w, C/4)].
        -> masks (B, K, 4h, 4w), iou (B, K), sam tokens (B, K, C), object score logits (B, 1);
           K = 3 with multimask_output else 1.
        """
        b, h, w, c = image_embeddings.shape
        out_tokens = mx.concatenate([self.obj_score_token.weight, self.iou_token.weight, self.mask_tokens.weight])
        tokens = mx.concatenate([mx.broadcast_to(out_tokens[None], (b, *out_tokens.shape)), sparse], axis=1)
        src = (image_embeddings + dense).reshape(b, h * w, c)
        pos = mx.broadcast_to(image_pe.reshape(1, h * w, c), (b, h * w, c))
        hs, src = self.transformer(tokens, src, pos)
        iou_token_out = hs[:, 1]
        mask_tokens_out = hs[:, 2: 2 + self.num_mask_tokens]

        feat_s0, feat_s1 = high_res_features
        up = self.upscale_conv1(src.reshape(b, h, w, c)) + feat_s1
        up = nn.gelu(self.upscale_layer_norm(up))
        up = nn.gelu(self.upscale_conv2(up) + feat_s0)  # (B, 4h, 4w, C/8)
        hyper_in = mx.stack([mlp(mask_tokens_out[:, i]) for i, mlp in enumerate(self.output_hypernetworks_mlps)],
                            axis=1)  # (B, M, C/8)
        hu, wu = up.shape[1:3]
        masks = (hyper_in @ up.reshape(b, hu * wu, -1).transpose(0, 2, 1)).reshape(b, -1, hu, wu)
        iou_pred = self.iou_prediction_head(iou_token_out)
        object_score_logits = self.pred_obj_score_head(hs[:, 0])

        if multimask_output:
            masks, iou_pred, sam_tokens = masks[:, 1:], iou_pred[:, 1:], mask_tokens_out[:, 1:]
        elif self.cfg.dynamic_multimask_via_stability:
            masks, iou_pred = self._dynamic_multimask_via_stability(masks, iou_pred)
            sam_tokens = mask_tokens_out[:, :1]
        else:
            masks, iou_pred, sam_tokens = masks[:, :1], iou_pred[:, :1], mask_tokens_out[:, :1]
        return masks, iou_pred, sam_tokens, object_score_logits

    def _dynamic_multimask_via_stability(self, masks: mx.array, iou: mx.array):
        """Use the single-mask output unless it is unstable, then fall back to the best of the three multimasks."""
        multi, multi_iou = masks[:, 1:], iou[:, 1:]
        best = mx.argmax(multi_iou, axis=-1)  # (B,)
        best_mask = mx.take_along_axis(multi, best[:, None, None, None], axis=1)
        best_iou = mx.take_along_axis(multi_iou, best[:, None], axis=1)
        single, single_iou = masks[:, :1], iou[:, :1]
        delta = self.cfg.dynamic_multimask_stability_delta
        flat = single.reshape(single.shape[0], -1)
        area_i = (flat > delta).sum(axis=-1).astype(mx.float32)
        area_u = (flat > -delta).sum(axis=-1).astype(mx.float32)
        stability = mx.where(area_u > 0, area_i / mx.maximum(area_u, 1), 1.0)
        stable = stability >= self.cfg.dynamic_multimask_stability_thresh  # (B,)
        return (mx.where(stable[:, None, None, None], single, best_mask),
                mx.where(stable[:, None], single_iou, best_iou))
