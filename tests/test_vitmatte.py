"""ViTMatte MLX port vs transformers, on a small random-init model (no pretrained weights needed)."""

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
from transformers import VitDetConfig as HFVitDetConfig  # noqa: E402
from transformers import VitMatteConfig as HFVitMatteConfig  # noqa: E402
from transformers import VitMatteForImageMatting as HFVitMatte  # noqa: E402
from transformers import VitMatteImageProcessorPil  # noqa: E402

from likeness_capture.core.weights import resolve  # noqa: E402
from likeness_capture.models import VITMATTE_SMALL as CARD  # noqa: E402
from likeness_capture.models.common import resample_taps  # noqa: E402
from likeness_capture.models.vitmatte import VITMATTE_SMALL_CONFIG, VitMatteConfig, convert, load, preprocess  # noqa: E402


def _randomize(module: torch.nn.Module, seed: int) -> None:
    """Replace every float parameter and buffer by seeded noise of a sensible scale, so no part of the graph is a
    no-op (transformers' init zeroes the relative positions and the residual blocks' last norm).

    Weight matrices and kernels: N(0, 1 / fan_in). Norm scales: 1 + N(0, 0.1^2). BN variances: U(0.5, 1.5).
    Everything else (biases, BN means, position tables): N(0, 0.1^2).
    """
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, t in [*module.named_parameters(), *module.named_buffers()]:
            if not t.is_floating_point():
                continue
            noise = torch.randn(t.shape, generator=g)
            if name.endswith("running_var"):
                t.copy_(torch.rand(t.shape, generator=g) + 0.5)
            elif name.endswith("weight") and t.ndim >= 2:
                t.copy_(noise / t[0].numel() ** 0.5)
            elif name.endswith("weight"):
                t.copy_(1 + 0.1 * noise)
            else:
                t.copy_(0.1 * noise)


def _tiny_hf(seed: int = 0) -> HFVitMatte:
    torch.manual_seed(seed)
    backbone = HFVitDetConfig(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, num_channels=4, patch_size=16,
        image_size=64,  # global rel-pos tables sized for a 4x4 grid; the test grid is 6x8 -> interpolated
        pretrain_image_size=32,  # 2x2 absolute positions -> bicubic-resized to 6x8
        window_size=4,  # 6x8 grid -> windows need padding
        window_block_indices=[0, 2], residual_block_indices=[1, 3],
        use_relative_position_embeddings=True, out_features=["stage4"],
    )
    cfg = HFVitMatteConfig(
        backbone_config=backbone, hidden_size=32, convstream_hidden_sizes=[8, 12, 16], fusion_hidden_sizes=[24, 16, 8, 8]
    )
    model = HFVitMatte(cfg).eval()
    _randomize(model, seed)
    return model


def _to_mlx(hf: HFVitMatte):
    cfg = VitMatteConfig.from_dict(hf.config.to_dict())
    return convert(cfg, {k: v.numpy() for k, v in hf.state_dict().items()})


def test_resample_taps_match_torch():
    x = torch.randn(1, 3, 7, 5)
    for mode, tmode in (("linear", "bilinear"), ("cubic", "bicubic")):
        for align in (False, True):
            for size in ((13, 4), (3, 9), (7, 5)):
                ref = torch.nn.functional.interpolate(x, size=size, mode=tmode, align_corners=align).numpy()
                ih, wh = resample_taps(7, size[0], mode, align)
                iw, ww = resample_taps(5, size[1], mode, align)
                xn = x.numpy()[0]
                rows = np.einsum("ok,cokw->cow", wh, xn[:, ih, :])
                out = np.einsum("pk,copk->cop", ww, rows[:, :, iw])
                np.testing.assert_allclose(out, ref[0], atol=1e-5)


def test_parity_random_weights():
    hf = _tiny_hf()
    mlx_model = _to_mlx(hf)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 4, 96, 128)).astype(np.float32)  # 6x8 patch grid
    logits = {}
    hf.decoder.matting_head.register_forward_hook(lambda mod, inp, out: logits.update(ref=out.numpy()))
    with torch.no_grad():
        ref_feat = hf.backbone(torch.from_numpy(x)).feature_maps[-1].numpy()
        ref_alpha = hf(torch.from_numpy(x)).alphas.numpy()
    ref_logits = logits["ref"]
    xm = mx.array(x.transpose(0, 2, 3, 1))
    feat = mlx_model.backbone(xm)
    out_logits = np.array(mlx_model.decoder.logits(feat, xm)).transpose(0, 3, 1, 2)
    alpha = np.array(mlx_model(xm)).transpose(0, 3, 1, 2)
    feat = np.array(feat).transpose(0, 3, 1, 2)

    err_feat = np.abs(feat - ref_feat).max()
    err_logits = np.abs(out_logits - ref_logits).max()
    err_alpha = np.abs(alpha - ref_alpha).max()
    print(f"\nViTMatte parity (fp32): backbone max|err| {err_feat:.2e} (max |ref| {np.abs(ref_feat).max():.1f}), "
          f"logits {err_logits:.2e} (max |ref| {np.abs(ref_logits).max():.1f}), alpha {err_alpha:.2e}")
    assert err_feat < 1e-5 * np.abs(ref_feat).max()
    assert err_logits < 1e-5 * np.abs(ref_logits).max()
    assert err_alpha < 1e-5


def test_half_precision_runs_close():
    mlx_model = _to_mlx(_tiny_hf())
    x = mx.array(np.random.default_rng(1).standard_normal((1, 96, 128, 4)).astype(np.float32))
    ref = np.array(mlx_model(x))
    for dtype in (mx.float16, mx.bfloat16):
        mlx_model.set_dtype(dtype)
        out = mlx_model(x.astype(dtype))
        assert out.dtype == dtype
        assert np.abs(np.array(out.astype(mx.float32)) - ref).max() < 0.05
        mlx_model.set_dtype(mx.float32)


def test_preprocess_matches_hf_processor():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (75, 101, 3), dtype=np.uint8)
    trimap = rng.choice(np.array([0, 128, 255], np.uint8), (75, 101))
    ref = VitMatteImageProcessorPil()(images=image, trimaps=trimap, return_tensors="np")["pixel_values"]
    ours = preprocess(image, trimap)
    assert ours.shape == (1, 96, 128, 4)
    np.testing.assert_allclose(ours.transpose(0, 3, 1, 2), ref, atol=1e-6)


@pytest.mark.weights
@pytest.mark.parametrize("name", ["vitmatte-small", "vitmatte-base"])
def test_pretrained_matches_transformers(name):
    try:
        path = resolve(name)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    if name == "vitmatte-small":
        assert VitMatteConfig.from_dict(json.loads((path / "config.json").read_text())) == VITMATTE_SMALL_CONFIG
    hf = HFVitMatte.from_pretrained(path, local_files_only=True).eval()
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (160, 224, 3), dtype=np.uint8)
    trimap = np.zeros((160, 224), np.uint8)
    trimap[40:120, 60:160] = 128
    trimap[60:100, 80:140] = 255
    x = preprocess(image, trimap)
    with torch.no_grad():
        ref = hf(torch.from_numpy(x.transpose(0, 3, 1, 2))).alphas.numpy()[0, 0]
    ours = np.array(load(path)(mx.array(x)))[0, ..., 0]
    err = np.abs(ours - ref).max()
    print(f"\n{name} pretrained parity (fp32): alpha max|err| {err:.2e}")
    assert err < 1e-4
