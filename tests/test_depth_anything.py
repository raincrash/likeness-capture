"""Depth Anything V2 MLX port vs transformers, on a small random-init model (no pretrained weights needed)."""

from __future__ import annotations

import json
import os

# MLX runs float32 matmuls in TF32 by default on recent GPUs (~1e-3 relative error). Parity is checked in true
# float32; the flag is read at the first matmul, so it must be set before any MLX computation.
os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from transformers import DepthAnythingConfig as HFDepthAnythingConfig  # noqa: E402
from transformers import DepthAnythingForDepthEstimation as HFDepthAnything  # noqa: E402
from transformers import Dinov2Config as HFDinov2Config  # noqa: E402
from transformers import DPTImageProcessorPil  # noqa: E402

from likeness_capture.core.weights import resolve  # noqa: E402
from likeness_capture.models import DEPTH_ANYTHING_V2_SMALL as CARD  # noqa: E402
from likeness_capture.models.depth_anything import DEPTH_ANYTHING_V2_SMALL_CONFIG, DepthAnythingConfig, convert, load, preprocess  # noqa: E402
from likeness_capture.models.depth_anything.convert import RENAMES  # noqa: E402

# The Depth-Anything-V2-Small-hf preprocessor_config.json.
HF_PROCESSOR_KWARGS = dict(
    do_resize=True, size={"height": 518, "width": 518}, keep_aspect_ratio=True, ensure_multiple_of=14, resample=3,
    do_rescale=True, do_normalize=True, image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225],
    do_pad=False,
)


def _randomize(module: torch.nn.Module, seed: int) -> None:
    """Seeded noise in every float parameter: weights N(0, 1/fan_in), norm/layer scales 1 + N(0, 0.1^2), rest
    N(0, 0.1^2)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, t in module.named_parameters():
            noise = torch.randn(t.shape, generator=g)
            if name.endswith("weight") and t.ndim >= 2:
                t.copy_(noise / t[0].numel() ** 0.5)
            elif name.endswith("weight") or name.endswith("lambda1"):
                t.copy_(1 + 0.1 * noise)
            else:
                t.copy_(0.1 * noise)


def _tiny_hf(seed: int = 0) -> HFDepthAnything:
    torch.manual_seed(seed)
    backbone = HFDinov2Config(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, patch_size=14,
        image_size=56,  # 4x4 position grid; the test inputs use 5x7 and 6x6 -> bicubic interpolation
        out_indices=[1, 2, 3, 4], reshape_hidden_states=False, apply_layernorm=True,
    )
    cfg = HFDepthAnythingConfig(
        backbone_config=backbone, patch_size=14, reassemble_hidden_size=32, neck_hidden_sizes=[8, 12, 16, 24],
        fusion_hidden_size=16, head_hidden_size=8,
    )
    model = HFDepthAnything(cfg).eval()
    _randomize(model, seed)
    return model


def _state_dict(hf: HFDepthAnything) -> dict[str, np.ndarray]:
    return {k: v.numpy() for k, v in hf.state_dict().items()}


@pytest.mark.parametrize("size", [(70, 98), (84, 84)])
def test_parity_random_weights(size):
    hf = _tiny_hf()
    model = convert(DepthAnythingConfig.from_dict(hf.config.to_dict()), _state_dict(hf))
    x = np.random.default_rng(0).standard_normal((2, 3, *size)).astype(np.float32)
    with torch.no_grad():
        ref = hf(torch.from_numpy(x)).predicted_depth.numpy()
        ref_feats = hf.backbone(torch.from_numpy(x)).feature_maps
    xm = mx.array(x.transpose(0, 2, 3, 1))
    feats = model.backbone(xm)
    out = np.array(model(xm))
    err_feat = max(np.abs(np.array(f) - r.numpy()).max() for f, r in zip(feats, ref_feats))
    err = np.abs(out - ref).max()
    print(f"\nDepth Anything parity (fp32, input {size}): backbone max|err| {err_feat:.2e}, "
          f"depth max|err| {err:.2e} (max |ref| {np.abs(ref).max():.2f})")
    assert out.shape == ref.shape
    assert (ref > 0).mean() > 0.03  # the final ReLU leaves non-zero depths to compare
    assert err_feat < 1e-5 * max(np.abs(r.numpy()).max() for r in ref_feats)
    assert err < 1e-5 * np.abs(ref).max()


def test_legacy_checkpoint_names():
    """Hub checkpoints use the pre-v5 DINOv2 names; they must load to the same model."""
    hf = _tiny_hf()
    sd = _state_dict(hf)
    legacy = {}
    for k, v in sd.items():
        k = (k.replace("attention.q_proj.", "attention.attention.query.")
              .replace("attention.k_proj.", "attention.attention.key.")
              .replace("attention.v_proj.", "attention.attention.value.")
              .replace("attention.o_proj.", "attention.output.dense."))
        legacy[k] = v
    legacy["backbone.embeddings.mask_token"] = np.zeros((1, 32), np.float32)
    assert len(RENAMES) == 4 and any("attention.attention.query" in k for k in legacy)
    cfg = DepthAnythingConfig.from_dict(hf.config.to_dict())
    x = mx.array(np.random.default_rng(0).standard_normal((1, 70, 70, 3)).astype(np.float32))
    a = np.array(convert(cfg, sd)(x))
    b = np.array(convert(cfg, legacy)(x))
    np.testing.assert_array_equal(a, b)


def test_half_precision_runs_close():
    hf = _tiny_hf()
    model = convert(DepthAnythingConfig.from_dict(hf.config.to_dict()), _state_dict(hf))
    x = mx.array(np.random.default_rng(1).standard_normal((1, 70, 98, 3)).astype(np.float32))
    ref = np.array(model(x))
    for dtype in (mx.float16, mx.bfloat16):
        model.set_dtype(dtype)
        out = model(x.astype(dtype))
        assert out.dtype == dtype
        assert np.abs(np.array(out.astype(mx.float32)) - ref).max() < 0.05 * np.abs(ref).max()
        model.set_dtype(mx.float32)


@pytest.mark.parametrize("shape", [(480, 640), (1080, 1920), (777, 333), (518, 518)])
def test_preprocess_matches_hf_processor(shape):
    image = np.random.default_rng(0).integers(0, 256, (*shape, 3), dtype=np.uint8)
    ref = DPTImageProcessorPil(**HF_PROCESSOR_KWARGS)(images=image, return_tensors="np")["pixel_values"]
    ours = preprocess(image)
    assert ours.shape[1] % 14 == 0 and ours.shape[2] % 14 == 0
    np.testing.assert_allclose(ours.transpose(0, 3, 1, 2), ref, atol=1e-5)


@pytest.mark.weights
def test_pretrained_matches_transformers():
    try:
        path = resolve(CARD.name)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    assert DepthAnythingConfig.from_dict(json.loads((path / "config.json").read_text())) == DEPTH_ANYTHING_V2_SMALL_CONFIG
    hf = HFDepthAnything.from_pretrained(path, local_files_only=True).eval()
    yy, xx = np.mgrid[0:240, 0:320]
    image = np.stack([xx % 256, yy % 256, (xx + yy) % 256], -1).astype(np.uint8)  # structured, not noise
    x = preprocess(image)
    with torch.no_grad():
        ref = hf(torch.from_numpy(x.transpose(0, 3, 1, 2))).predicted_depth.numpy()
    out = np.array(load(path)(mx.array(x)))
    err = np.abs(out - ref).max()
    print(f"\nDepth Anything V2 Small pretrained parity (fp32): max|err| {err:.2e} (max |ref| {np.abs(ref).max():.2f})")
    assert err < 1e-4 * np.abs(ref).max()
