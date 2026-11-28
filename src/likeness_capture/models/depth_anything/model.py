"""Depth Anything V2 (Yang et al. 2024) in MLX: a DINOv2 ViT backbone and a DPT head.

Mirrors ``transformers.DepthAnythingForDepthEstimation`` with a ``Dinov2Backbone``; module and parameter names
match the transformers (v5) state dict. Everything is NHWC.

    pixel_values (B, H, W, 3)  ImageNet-normalised; H, W multiples of 14
      backbone: DINOv2, patch 14, cls token + bicubic-interpolated position embeddings
        -> 4 layer-normed hidden states (B, 1 + h*w, C), h = H/14, w = W/14
      neck: reassemble to (B, 4h, 4w), (B, 2h, 2w), (B, h, w), (B, h/2, w/2) and fuse coarse to fine
      head: conv, upsample to (H, W), conv, ReLU, conv, ReLU
        -> predicted_depth (B, H, W), relative inverse depth (larger = nearer)
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import mlx.core as mx
import mlx.nn as nn

from ..common import Mlp, interpolate_pos_grid, resize


@dataclass
class Dinov2Config:
    """Fields and defaults of ``transformers.Dinov2Config`` that inference needs."""

    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    mlp_ratio: int = 4
    layer_norm_eps: float = 1e-6
    image_size: int = 224  # sets the size of the position-embedding grid
    patch_size: int = 14
    num_channels: int = 3
    qkv_bias: bool = True
    layerscale_value: float = 1.0
    use_swiglu_ffn: bool = False
    out_indices: list[int] | None = None  # layers whose outputs feed the neck (0 = embeddings)
    apply_layernorm: bool = True
    reshape_hidden_states: bool = True
    hidden_act: str = "gelu"

    @classmethod
    def from_dict(cls, d: dict) -> "Dinov2Config":
        kw = {f.name: d[f.name] for f in fields(cls) if f.name in d}
        if kw.get("out_indices") is None and d.get("out_features"):
            kw["out_indices"] = [int(s.removeprefix("stage")) for s in d["out_features"]]
        return cls(**kw)


@dataclass
class DepthAnythingConfig:
    """Fields and defaults of ``transformers.DepthAnythingConfig``."""

    backbone_config: Dinov2Config = field(default_factory=Dinov2Config)
    patch_size: int = 14
    reassemble_hidden_size: int = 384
    reassemble_factors: list[float] = field(default_factory=lambda: [4, 2, 1, 0.5])
    neck_hidden_sizes: list[int] = field(default_factory=lambda: [48, 96, 192, 384])
    fusion_hidden_size: int = 64
    head_in_index: int = -1
    head_hidden_size: int = 32
    depth_estimation_type: str = "relative"
    max_depth: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "DepthAnythingConfig":
        """From a transformers ``config.json`` (absent keys take the transformers defaults)."""
        kw = {f.name: d[f.name] for f in fields(cls) if f.name in d and f.name != "backbone_config"}
        if kw.get("max_depth") is None:
            kw.pop("max_depth", None)
        return cls(backbone_config=Dinov2Config.from_dict(d.get("backbone_config") or {}), **kw)


# depth-anything/Depth-Anything-V2-Small-hf. The loader reads the checkpoint's config.json; this preset is for
# benchmarks and documentation.
DEPTH_ANYTHING_V2_SMALL_CONFIG = DepthAnythingConfig(
    backbone_config=Dinov2Config(
        hidden_size=384, num_hidden_layers=12, num_attention_heads=6, image_size=518, patch_size=14,
        out_indices=[3, 6, 9, 12], apply_layernorm=True, reshape_hidden_states=False,
    ),
    reassemble_hidden_size=384,
    neck_hidden_sizes=[48, 96, 192, 384],
    fusion_hidden_size=64,
    head_hidden_size=32,
)


# --------------------------------------------------------------------------------------------------------------
# Backbone (DINOv2)
# --------------------------------------------------------------------------------------------------------------


class Dinov2PatchEmbeddings(nn.Module):
    def __init__(self, config: Dinov2Config):
        super().__init__()
        p = config.patch_size
        self.projection = nn.Conv2d(config.num_channels, config.hidden_size, kernel_size=p, stride=p)

    def __call__(self, pixel_values: mx.array) -> mx.array:
        x = self.projection(pixel_values)  # (B, h, w, C)
        return x.reshape(x.shape[0], -1, x.shape[-1])  # (B, h*w, C), row-major like torch's flatten(2)


class Dinov2Embeddings(nn.Module):
    """[cls, patches] + position embeddings, the patch part bicubically resized to the input's grid."""

    def __init__(self, config: Dinov2Config):
        super().__init__()
        n = (config.image_size // config.patch_size) ** 2
        self.patch_size = config.patch_size
        self.cls_token = mx.zeros((1, 1, config.hidden_size))
        self.position_embeddings = mx.zeros((1, n + 1, config.hidden_size))
        self.patch_embeddings = Dinov2PatchEmbeddings(config)

    def __call__(self, pixel_values: mx.array) -> mx.array:
        b, h, w, _ = pixel_values.shape
        grid = (h // self.patch_size, w // self.patch_size)
        x = self.patch_embeddings(pixel_values)
        cls = mx.broadcast_to(self.cls_token, (b, 1, x.shape[-1])).astype(x.dtype)
        x = mx.concatenate([cls, x], axis=1)  # (B, 1 + h*w, C)
        pos = self.position_embeddings[0]
        patch_pos = interpolate_pos_grid(pos[1:], grid).reshape(-1, pos.shape[-1])
        return x + mx.concatenate([pos[:1], patch_pos], axis=0)[None]


class Dinov2Attention(nn.Module):
    def __init__(self, config: Dinov2Config):
        super().__init__()
        dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.scale = (dim // self.num_heads) ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=config.qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=config.qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=config.qkv_bias)
        self.o_proj = nn.Linear(dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, c = x.shape

        def heads(t):  # (B, N, C) -> (B, nh, N, D)
            return t.reshape(b, n, self.num_heads, -1).transpose(0, 2, 1, 3)

        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, n, c))


class Dinov2LayerScale(nn.Module):
    def __init__(self, config: Dinov2Config):
        super().__init__()
        self.lambda1 = mx.full((config.hidden_size,), config.layerscale_value)

    def __call__(self, x: mx.array) -> mx.array:
        return x * self.lambda1


class Dinov2Layer(nn.Module):
    """x + ls1(attn(norm1(x))); x + ls2(mlp(norm2(x)))."""

    def __init__(self, config: Dinov2Config):
        super().__init__()
        if config.use_swiglu_ffn:
            raise NotImplementedError("SwiGLU FFN (DINOv2 giant) is not ported")
        dim = config.hidden_size
        self.norm1 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.attention = Dinov2Attention(config)
        self.layer_scale1 = Dinov2LayerScale(config)
        self.norm2 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.mlp = Mlp(dim, int(dim * config.mlp_ratio))
        self.layer_scale2 = Dinov2LayerScale(config)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class Dinov2Encoder(nn.Module):
    def __init__(self, config: Dinov2Config):
        super().__init__()
        self.layer = [Dinov2Layer(config) for _ in range(config.num_hidden_layers)]


class Dinov2Backbone(nn.Module):
    """(B, H, W, 3) -> hidden states after layers ``out_indices``, layer-normed: list of (B, 1 + h*w, C)."""

    def __init__(self, config: Dinov2Config):
        super().__init__()
        if config.reshape_hidden_states:
            raise NotImplementedError("only reshape_hidden_states=False (as in Depth Anything) is ported")
        self.out_indices = list(config.out_indices or [config.num_hidden_layers])
        self.apply_layernorm = config.apply_layernorm
        self.embeddings = Dinov2Embeddings(config)
        self.encoder = Dinov2Encoder(config)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def __call__(self, pixel_values: mx.array) -> list[mx.array]:
        x = self.embeddings(pixel_values)
        outs = [x] if 0 in self.out_indices else []
        for i, layer in enumerate(self.encoder.layer, start=1):
            if i > max(self.out_indices):
                break
            x = layer(x)
            if i in self.out_indices:
                outs.append(x)
        return [self.layernorm(o) for o in outs] if self.apply_layernorm else outs


# --------------------------------------------------------------------------------------------------------------
# Neck and head (DPT)
# --------------------------------------------------------------------------------------------------------------


class DepthAnythingReassembleLayer(nn.Module):
    """1x1 projection, then resize by ``factor``: transposed conv (>1), identity (1) or strided conv (<1)."""

    def __init__(self, config: DepthAnythingConfig, channels: int, factor: float):
        super().__init__()
        self.projection = nn.Conv2d(config.reassemble_hidden_size, channels, kernel_size=1)
        if factor > 1:
            f = int(factor)
            self.resize = nn.ConvTranspose2d(channels, channels, kernel_size=f, stride=f)
        elif factor < 1:
            self.resize = nn.Conv2d(channels, channels, kernel_size=3, stride=int(1 / factor), padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.projection(x)
        return self.resize(x) if "resize" in self else x


class DepthAnythingReassembleStage(nn.Module):
    def __init__(self, config: DepthAnythingConfig):
        super().__init__()
        self.layers = [
            DepthAnythingReassembleLayer(config, c, f) for c, f in zip(config.neck_hidden_sizes, config.reassemble_factors)
        ]

    def __call__(self, hidden_states: list[mx.array], patch_height: int, patch_width: int) -> list[mx.array]:
        out = []
        for layer, h in zip(self.layers, hidden_states):
            h = h[:, 1:]  # drop the cls token
            out.append(layer(h.reshape(h.shape[0], patch_height, patch_width, h.shape[-1])))
        return out


class DepthAnythingPreActResidualLayer(nn.Module):
    """x + conv2(relu(conv1(relu(x))))."""

    def __init__(self, config: DepthAnythingConfig):
        super().__init__()
        c = config.fusion_hidden_size
        self.convolution1 = nn.Conv2d(c, c, kernel_size=3, padding=1)
        self.convolution2 = nn.Conv2d(c, c, kernel_size=3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.convolution2(nn.relu(self.convolution1(nn.relu(x))))


class DepthAnythingFeatureFusionLayer(nn.Module):
    """Add the (refined) skip feature, refine, upsample (bilinear, align_corners=True), 1x1 projection."""

    def __init__(self, config: DepthAnythingConfig):
        super().__init__()
        c = config.fusion_hidden_size
        self.projection = nn.Conv2d(c, c, kernel_size=1)
        self.residual_layer1 = DepthAnythingPreActResidualLayer(config)
        self.residual_layer2 = DepthAnythingPreActResidualLayer(config)

    def __call__(self, x: mx.array, residual: mx.array | None = None, size: tuple[int, int] | None = None):
        if residual is not None:
            if residual.shape != x.shape:
                residual = resize(residual, x.shape[1:3], mode="linear", align_corners=False)
            x = x + self.residual_layer1(residual)
        x = self.residual_layer2(x)
        size = size if size is not None else (2 * x.shape[1], 2 * x.shape[2])
        return self.projection(resize(x, size, mode="linear", align_corners=True))


class DepthAnythingFeatureFusionStage(nn.Module):
    def __init__(self, config: DepthAnythingConfig):
        super().__init__()
        self.layers = [DepthAnythingFeatureFusionLayer(config) for _ in config.neck_hidden_sizes]

    def __call__(self, hidden_states: list[mx.array]) -> list[mx.array]:
        hidden_states = hidden_states[::-1]  # coarsest first
        fused, out = None, []
        for i, (h, layer) in enumerate(zip(hidden_states, self.layers)):
            size = hidden_states[i + 1].shape[1:3] if i + 1 < len(hidden_states) else None
            fused = layer(h, size=size) if fused is None else layer(fused, h, size=size)
            out.append(fused)
        return out


class DepthAnythingNeck(nn.Module):
    def __init__(self, config: DepthAnythingConfig):
        super().__init__()
        self.reassemble_stage = DepthAnythingReassembleStage(config)
        self.convs = [nn.Conv2d(c, config.fusion_hidden_size, 3, padding=1, bias=False) for c in config.neck_hidden_sizes]
        self.fusion_stage = DepthAnythingFeatureFusionStage(config)

    def __call__(self, hidden_states: list[mx.array], patch_height: int, patch_width: int) -> list[mx.array]:
        feats = self.reassemble_stage(hidden_states, patch_height, patch_width)
        return self.fusion_stage([conv(f) for conv, f in zip(self.convs, feats)])


class DepthAnythingDepthEstimationHead(nn.Module):
    def __init__(self, config: DepthAnythingConfig):
        super().__init__()
        c = config.fusion_hidden_size
        self.head_in_index = config.head_in_index
        self.patch_size = config.patch_size
        self.conv1 = nn.Conv2d(c, c // 2, 3, padding=1)
        self.conv2 = nn.Conv2d(c // 2, config.head_hidden_size, 3, padding=1)
        self.conv3 = nn.Conv2d(config.head_hidden_size, 1, 1)
        if config.depth_estimation_type not in ("relative", "metric"):
            raise ValueError(f"unknown depth_estimation_type {config.depth_estimation_type!r}")
        self.metric = config.depth_estimation_type == "metric"
        self.max_depth = config.max_depth

    def __call__(self, hidden_states: list[mx.array], patch_height: int, patch_width: int) -> mx.array:
        x = self.conv1(hidden_states[self.head_in_index])
        x = resize(x, (patch_height * self.patch_size, patch_width * self.patch_size), "linear", align_corners=True)
        x = self.conv3(nn.relu(self.conv2(x)))
        x = (mx.sigmoid(x) if self.metric else nn.relu(x)) * self.max_depth
        return x[..., 0]  # (B, H, W)


class DepthAnythingForDepthEstimation(nn.Module):
    """pixel_values (B, H, W, 3) -> predicted_depth (B, 14 * (H // 14), 14 * (W // 14))."""

    def __init__(self, config: DepthAnythingConfig):
        super().__init__()
        self.config = config
        self.backbone = Dinov2Backbone(config.backbone_config)
        self.neck = DepthAnythingNeck(config)
        self.head = DepthAnythingDepthEstimationHead(config)

    def __call__(self, pixel_values: mx.array) -> mx.array:
        ph = pixel_values.shape[1] // self.config.patch_size
        pw = pixel_values.shape[2] // self.config.patch_size
        hidden_states = self.neck(self.backbone(pixel_values), ph, pw)
        return self.head(hidden_states, ph, pw)
