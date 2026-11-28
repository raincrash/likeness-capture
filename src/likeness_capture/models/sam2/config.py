"""SAM 2.1 hyper-parameters, read from a Hugging Face ``Sam2VideoConfig`` (config.json) dictionary.

Field names follow ``transformers.Sam2VideoConfig`` and its sub-configs, so a value can be looked up in the
reference by the same name. Defaults are those of ``facebook/sam2.1-hiera-tiny``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields


@dataclass
class HieraConfig:
    """``Sam2HieraDetConfig``: the Hiera image backbone."""

    hidden_size: int = 96
    num_channels: int = 3
    image_size: list[int] = field(default_factory=lambda: [1024, 1024])
    patch_kernel_size: list[int] = field(default_factory=lambda: [7, 7])
    patch_stride: list[int] = field(default_factory=lambda: [4, 4])
    patch_padding: list[int] = field(default_factory=lambda: [3, 3])
    query_stride: list[int] = field(default_factory=lambda: [2, 2])
    window_positional_embedding_background_size: list[int] = field(default_factory=lambda: [7, 7])
    num_query_pool_stages: int = 3
    blocks_per_stage: list[int] = field(default_factory=lambda: [1, 2, 7, 2])
    embed_dim_per_stage: list[int] = field(default_factory=lambda: [96, 192, 384, 768])
    num_attention_heads_per_stage: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    window_size_per_stage: list[int] = field(default_factory=lambda: [8, 4, 14, 7])
    global_attention_blocks: list[int] = field(default_factory=lambda: [5, 7, 9])
    mlp_ratio: float = 4.0
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-6


@dataclass
class VisionConfig:
    """``Sam2VisionConfig``: backbone plus FPN neck."""

    backbone_config: HieraConfig = field(default_factory=HieraConfig)
    backbone_channel_list: list[int] = field(default_factory=lambda: [768, 384, 192, 96])
    backbone_feature_sizes: list[list[int]] = field(default_factory=lambda: [[256, 256], [128, 128], [64, 64]])
    fpn_hidden_size: int = 256
    fpn_kernel_size: int = 1
    fpn_stride: int = 1
    fpn_padding: int = 0
    fpn_top_down_levels: list[int] = field(default_factory=lambda: [2, 3])
    num_feature_levels: int = 3


@dataclass
class PromptEncoderConfig:
    """``Sam2VideoPromptEncoderConfig``."""

    hidden_size: int = 256
    image_size: int = 1024
    patch_size: int = 16
    num_point_embeddings: int = 4
    scale: float = 1.0


@dataclass
class MaskDecoderConfig:
    """``Sam2VideoMaskDecoderConfig``."""

    hidden_size: int = 256
    mlp_dim: int = 2048
    num_hidden_layers: int = 2
    num_attention_heads: int = 8
    attention_downsample_rate: int = 2
    num_multimask_outputs: int = 3
    iou_head_depth: int = 3
    iou_head_hidden_dim: int = 256
    dynamic_multimask_via_stability: bool = True
    dynamic_multimask_stability_delta: float = 0.05
    dynamic_multimask_stability_thresh: float = 0.98


@dataclass
class Sam2Config:
    """``Sam2VideoConfig``: the full video model (image encoder, prompt encoder, mask decoder and memory)."""

    vision_config: VisionConfig = field(default_factory=VisionConfig)
    prompt_encoder_config: PromptEncoderConfig = field(default_factory=PromptEncoderConfig)
    mask_decoder_config: MaskDecoderConfig = field(default_factory=MaskDecoderConfig)
    image_size: int = 1024
    num_maskmem: int = 7
    sigmoid_scale_for_mem_enc: float = 20.0
    sigmoid_bias_for_mem_enc: float = -10.0
    enable_occlusion_spatial_embedding: bool = True
    multimask_output_in_sam: bool = True
    multimask_min_pt_num: int = 0
    multimask_max_pt_num: int = 1
    multimask_output_for_tracking: bool = True
    max_object_pointers_in_encoder: int = 16
    max_cond_frame_num: int = -1
    enable_temporal_pos_encoding_for_object_pointers: bool = True
    memory_attention_hidden_size: int = 256
    memory_attention_num_layers: int = 4
    memory_attention_num_attention_heads: int = 1
    memory_attention_downsample_rate: int = 1
    memory_attention_feed_forward_hidden_size: int = 2048
    memory_attention_feed_forward_hidden_act: str = "relu"
    memory_attention_rope_feat_sizes: list[int] = field(default_factory=lambda: [64, 64])
    memory_attention_rope_theta: float = 10000.0
    memory_encoder_hidden_size: int = 256
    memory_encoder_output_channels: int = 64
    mask_downsampler_embed_dim: int = 256
    mask_downsampler_kernel_size: int = 3
    mask_downsampler_stride: int = 2
    mask_downsampler_padding: int = 1
    mask_downsampler_total_stride: int = 16
    memory_fuser_num_layers: int = 2
    memory_fuser_embed_dim: int = 256
    memory_fuser_intermediate_dim: int = 1024
    memory_fuser_kernel_size: int = 7
    memory_fuser_padding: int = 3

    @classmethod
    def from_dict(cls, d: dict) -> "Sam2Config":
        """Build from a ``Sam2VideoConfig.to_dict()`` / config.json dictionary (unknown keys are ignored)."""
        d = dict(d)
        vision = dict(d.pop("vision_config", None) or {})
        backbone = _pick(HieraConfig, vision.pop("backbone_config", None) or {})
        cfg = _pick(cls, d)
        cfg.vision_config = _pick(VisionConfig, vision)
        cfg.vision_config.backbone_config = backbone
        cfg.prompt_encoder_config = _pick(PromptEncoderConfig, d.get("prompt_encoder_config") or {})
        cfg.mask_decoder_config = _pick(MaskDecoderConfig, d.get("mask_decoder_config") or {})
        # transformers >= 4.57 moved the RoPE base into rope_parameters; older config.json files have the flat key.
        rope = d.get("rope_parameters") or {}
        cfg.memory_attention_rope_theta = float(rope.get("rope_theta", d.get("memory_attention_rope_theta", 10000.0)))
        return cfg


def _pick(cls, d: dict):
    names = {f.name for f in fields(cls)}
    nested = {"vision_config", "prompt_encoder_config", "mask_decoder_config", "backbone_config"}
    return cls(**{k: v for k, v in d.items() if k in names and k not in nested and v is not None})
