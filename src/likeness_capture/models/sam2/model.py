"""``Sam2VideoModel`` in MLX: the parameters of SAM 2.1 and its per-frame computations.

Stateless: the frame-to-frame bookkeeping (which memories exist, which frames were prompted) lives in
:class:`likeness_capture.models.sam2.predictor.Sam2Video`. Method names follow the private methods of
``transformers.Sam2VideoModel`` that they port.

Conventions: images are NHWC; S = ``image_size`` (1024 for released checkpoints), h = w = S/16 is the
top-level feature grid, C = 256 the feature width and Cm = 64 the memory width.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import Sam2Config
from .decoder import Sam2MaskDecoder, Sam2PositionalEmbedding, Sam2PromptEncoder
from .memory import Sam2VideoMemoryAttention, Sam2VideoMemoryEncoder
from .ops import FeedForward, resize_hw, sine_1d
from .vision import Sam2VisionModel

NO_OBJ_SCORE = -1024.0  # mask logit used where the object is predicted absent


class Sam2VideoModel(nn.Module):
    """SAM 2.1 (image encoder, prompt encoder, mask decoder, memory attention and memory encoder)."""

    def __init__(self, cfg: Sam2Config):
        super().__init__()
        self.cfg = cfg
        c = cfg.vision_config.fpn_hidden_size
        cm = cfg.memory_encoder_output_channels
        self.shared_image_embedding = Sam2PositionalEmbedding(cfg.prompt_encoder_config)
        self.vision_encoder = Sam2VisionModel(cfg.vision_config)
        self.prompt_encoder = Sam2PromptEncoder(cfg.prompt_encoder_config)
        self.mask_decoder = Sam2MaskDecoder(cfg.mask_decoder_config)
        self.no_memory_embedding = mx.zeros((1, 1, c))
        self.memory_attention = Sam2VideoMemoryAttention(cfg)
        self.memory_encoder = Sam2VideoMemoryEncoder(cfg)
        self.memory_temporal_positional_encoding = mx.zeros((cfg.num_maskmem, 1, 1, cm))
        self.no_object_pointer = mx.zeros((1, c))
        self.object_pointer_proj = FeedForward(c, c, c, 3)
        if cfg.enable_temporal_pos_encoding_for_object_pointers:
            self.temporal_positional_encoding_projection_layer = nn.Linear(c, cm)
        if cfg.enable_occlusion_spatial_embedding:
            self.occlusion_spatial_embedding_parameter = mx.zeros((1, cm))

    # ----------------------------------------------------------------------------------------------- image
    def get_image_features(self, pixel_values: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        """(B, S, S, 3) -> FPN features [(B, 4h, 4w, C/8), (B, 2h, 2w, C/4), (B, h, w, C)] and their encodings.

        The two high-resolution levels are pre-projected by the decoder's conv_s0 / conv_s1 (as the reference does).
        """
        feats, pos = self.vision_encoder(pixel_values)
        feats[0] = self.mask_decoder.conv_s0(feats[0])
        feats[1] = self.mask_decoder.conv_s1(feats[1])
        return feats, pos

    def get_image_wide_positional_embeddings(self) -> mx.array:
        """Fourier encoding of the decoder's pixel grid: (1, h, w, C)."""
        h, w = self.prompt_encoder.image_embedding_size
        y = (mx.arange(h, dtype=mx.float32) + 0.5) / h
        x = (mx.arange(w, dtype=mx.float32) + 0.5) / w
        grid = mx.stack([mx.broadcast_to(x[None, :], (h, w)), mx.broadcast_to(y[:, None], (h, w))], axis=-1)
        return self.shared_image_embedding(grid)[None]

    def decode(self, image_embeddings: list[mx.array], points: mx.array | None = None, labels: mx.array | None = None,
               boxes: mx.array | None = None, multimask_output: bool = True):
        """Prompt encoder + mask decoder, as in ``Sam2Model.forward`` after the image encoder.

        image_embeddings: [s0, s1, top] from :meth:`get_image_features` (top already conditioned).
        points (B, N, 2) and boxes (B, 4) are in S x S input pixels; labels (B, N) int: 1 positive, 0 negative,
        2 / 3 box corners, -1 not-a-point. Returns masks (B, K, 4h, 4w), iou (B, K), tokens (B, K, C), score (B, 1).
        """
        b = image_embeddings[-1].shape[0]
        if points is None and boxes is None:  # pad with a single not-a-point
            points = mx.zeros((b, 1, 2), image_embeddings[-1].dtype)
            labels = -mx.ones((b, 1), mx.int32)
        sparse, dense = self.prompt_encoder(points, labels, boxes, b)
        dt = image_embeddings[-1].dtype
        return self.mask_decoder(image_embeddings[-1], self.get_image_wide_positional_embeddings().astype(dt),
                                 sparse.astype(dt), dense.astype(dt), multimask_output, image_embeddings[:-1])

    def single_frame_forward(self, image_embeddings: list[mx.array], points: mx.array | None,
                             labels: mx.array | None, multimask_output: bool) -> dict[str, mx.array]:
        """``_single_frame_forward``: decode, gate by the object score, pick the best mask, make the object pointer.

        -> pred_masks (B, 1, 4h, 4w), high_res_masks (B, 1, S, S), object_pointer (B, C),
           object_score_logits (B, 1), iou_scores (B, K).
        """
        masks, iou, tokens, score = self.decode(image_embeddings, points, labels, None, multimask_output)
        appearing = score > 0  # (B, 1)
        masks = mx.where(appearing[:, :, None, None], masks, NO_OBJ_SCORE)
        if multimask_output:
            best = mx.argmax(iou, axis=-1)  # (B,)
            low = mx.take_along_axis(masks, best[:, None, None, None], axis=1)
            token = mx.take_along_axis(tokens, best[:, None, None], axis=1)[:, 0]
        else:
            low, token = masks[:, :1], tokens[:, 0]
        s = self.cfg.image_size
        high = resize_hw(low, (s, s))
        lam = appearing.astype(token.dtype)
        pointer = lam * self.object_pointer_proj(token) + (1 - lam) * self.no_object_pointer
        return {"pred_masks": low, "high_res_masks": high, "object_pointer": pointer,
                "object_score_logits": score, "iou_scores": iou}

    # ----------------------------------------------------------------------------------------------- memory
    def encode_new_memory(self, top_features: mx.array, high_res_masks: mx.array, object_score_logits: mx.array,
                          binarize: bool) -> tuple[mx.array, mx.array]:
        """``_encode_new_memory``: features (B, h, w, C) + mask logits (B, 1, S, S) -> memory (B, hw, Cm) bf16,
        encoding (hw, Cm). Masks from prompts are binarised, tracked masks go through a sigmoid."""
        m = (high_res_masks > 0).astype(high_res_masks.dtype) if binarize else mx.sigmoid(high_res_masks)
        m = m * self.cfg.sigmoid_scale_for_mem_enc + self.cfg.sigmoid_bias_for_mem_enc
        feats, pos = self.memory_encoder(top_features, m.transpose(0, 2, 3, 1))
        if self.cfg.enable_occlusion_spatial_embedding:
            absent = 1 - (object_score_logits > 0).astype(feats.dtype)  # (B, 1)
            feats = feats + absent[:, :, None, None] * self.occlusion_spatial_embedding_parameter
        b, h, w, cm = feats.shape
        # The reference stores memories in bfloat16 regardless of the compute dtype; we keep that for parity.
        return feats.reshape(b, h * w, cm).astype(mx.bfloat16), pos.reshape(h * w, cm)

    def object_pointer_tokens(self, pointers: list[mx.array], temporal_offsets: list[int],
                              max_object_pointers: int) -> tuple[mx.array, mx.array]:
        """``_process_object_pointers``: P pointers (B, C) -> tokens (B, P*C/Cm, Cm) and their temporal encoding."""
        c = self.cfg.vision_config.fpn_hidden_size
        cm = self.cfg.memory_encoder_output_channels
        ptr = mx.stack(pointers, axis=1)  # (B, P, C)
        b, p, _ = ptr.shape
        if self.cfg.enable_temporal_pos_encoding_for_object_pointers:
            t = mx.array(temporal_offsets, dtype=mx.float32) / float(max_object_pointers - 1)
            pe = self.temporal_positional_encoding_projection_layer(sine_1d(t, c).astype(ptr.dtype))  # (P, Cm)
        else:
            pe = mx.zeros((p, cm), ptr.dtype)
        split = c // cm
        if split > 1:  # each C-wide pointer becomes `split` Cm-wide tokens
            ptr = ptr.reshape(b, p * split, cm)
            pe = mx.repeat(pe, split, axis=0)
        return ptr, mx.broadcast_to(pe[None], (b, *pe.shape))

    def condition_on_memory(self, top_features: mx.array, top_pos: mx.array, memories: list[mx.array],
                            memory_pos: list[mx.array], num_pointer_tokens: int) -> mx.array:
        """Memory attention: features (B, h, w, C), pos (h, w, C), memory chunks (B, Mi, Cm) -> (B, h, w, C)."""
        b, h, w, c = top_features.shape
        dt = top_features.dtype
        memory = mx.concatenate([m.astype(dt) for m in memories], axis=1)
        mpos = mx.concatenate([mx.broadcast_to(p, (b, *p.shape[-2:])).astype(dt) for p in memory_pos], axis=1)
        out = self.memory_attention(top_features.reshape(b, h * w, c),
                                    mx.broadcast_to(top_pos.reshape(1, h * w, c), (b, h * w, c)),
                                    memory, mpos, num_pointer_tokens)
        return out.reshape(b, h, w, c)
