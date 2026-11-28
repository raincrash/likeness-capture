"""Parity of the MLX SAM 2.1 port against transformers' Sam2Model / Sam2VideoModel.

A small random-init model (seeded) is converted from its torch state dict, so no pretrained weights are needed.
Weights are re-drawn at unit scale (``_randomize``) so that every parameter, including the ones transformers
initialises to zero, influences the outputs.
"""

from __future__ import annotations

import math
import os

# MLX runs float32 matmuls in TF32 by default on recent GPUs (~1e-3 relative error). Parity is checked in true
# float32; the flag is read once, before the first matmul.
os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
F = torch.nn.functional

from likeness_capture.models.sam2 import Sam2Video, preprocess  # noqa: E402
from likeness_capture.models.sam2.convert import model_from_state_dict  # noqa: E402

S = 128  # input size of the tiny model (feature grids 32 / 16 / 8)
RTOL = 1e-3
MEMORY_GAIN = 3.0


def tiny_config() -> dict:
    backbone = dict(hidden_size=16, embed_dim_per_stage=[16, 32, 64, 128], num_attention_heads_per_stage=[1, 2, 4, 8],
                    blocks_per_stage=[1, 2, 3, 2], global_attention_blocks=[4, 7],
                    window_size_per_stage=[8, 4, 14, 7], image_size=[S, S])
    vision = dict(backbone_config=dict(model_type="sam2_hiera_det_model", **backbone),
                  backbone_channel_list=[128, 64, 32, 16], backbone_feature_sizes=[[32, 32], [16, 16], [8, 8]],
                  fpn_hidden_size=128)
    return dict(
        vision_config=dict(model_type="sam2_vision_model", **vision),
        prompt_encoder_config=dict(hidden_size=128, image_size=S, patch_size=16),
        mask_decoder_config=dict(hidden_size=128, mlp_dim=256, num_attention_heads=8, iou_head_hidden_dim=128),
        image_size=S, memory_attention_hidden_size=128, memory_attention_num_layers=2,
        memory_attention_feed_forward_hidden_size=256, memory_attention_rope_feat_sizes=[8, 8],
        memory_encoder_hidden_size=128, memory_encoder_output_channels=64, mask_downsampler_embed_dim=128,
        memory_fuser_embed_dim=128, memory_fuser_intermediate_dim=256,
    )


def _randomize(model) -> None:
    """Re-draw every parameter: fan-in scaled kernels, LayerNorm gains near 1, O(0.3) everything else."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.1 * r)
            elif p.ndim >= 2 and name.endswith("weight") and "embed" not in name and "token" not in name:
                p.copy_(r / math.sqrt(p[0].numel()))
            else:
                p.copy_(0.3 * r)
        for name, b in model.named_buffers():
            if name.endswith("positional_embedding"):
                b.copy_(torch.randn(b.shape, generator=g))
        # Sharpen attention to the memory bank so that tracked frames depend strongly on the memories.
        for layer in model.memory_attention.layers:
            for proj in ("q_proj", "k_proj", "v_proj"):
                getattr(layer.cross_attn_image, proj).weight.mul_(MEMORY_GAIN)


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    cfg = transformers.Sam2VideoConfig(**tiny_config())
    ref = transformers.Sam2VideoModel(cfg).eval()
    _randomize(ref)
    state = {k: v.numpy() for k, v in ref.state_dict().items()}
    ours = model_from_state_dict(cfg.to_dict(), state)
    return ref, ours


def _frames(n: int, h: int = 96, w: int = 160) -> list[np.ndarray]:
    """Synthetic video: a bright disc moving over a smooth gradient."""
    yy, xx = np.mgrid[:h, :w]
    out = []
    for t in range(n):
        img = np.stack([xx * 255 / w, yy * 255 / h, np.full_like(xx, 80)], -1).astype(np.float32)
        disc = (xx - 50 - 8 * t) ** 2 + (yy - 48) ** 2 < 20 ** 2
        img[disc] = (240, 220, 30)
        out.append(img.astype(np.uint8))
    return out


def _check(name: str, ours, ref, rtol: float = RTOL) -> float:
    ours, ref = np.asarray(ours, np.float32), np.asarray(ref, np.float32)
    assert ours.shape == ref.shape, (name, ours.shape, ref.shape)
    err = float(np.abs(ours - ref).max())
    scale = float(np.abs(ref).max()) or 1.0
    print(f"{name}: max abs err {err:.2e} (max |ref| {scale:.2e})")
    assert err <= rtol * scale + 1e-5, (name, err, scale)
    return err


def _nchw(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def test_image_encoder_features(models):
    ref, ours = models
    pix = preprocess(_frames(1)[0], S)[None]
    with torch.no_grad():
        out = ref.get_image_features(_nchw(pix))
    feats, pos = ours.get_image_features(mx.array(pix))
    for lvl, (r, f) in enumerate(zip(out.fpn_hidden_states, feats)):
        hw = f.shape[1:3]
        r = r.permute(1, 0, 2).reshape(1, *hw, -1).numpy()  # (HW, B, C) -> (B, H, W, C)
        _check(f"fpn level {lvl}", f, r)
    for lvl, (r, p) in enumerate(zip(out.fpn_position_encoding, pos)):
        _check(f"fpn pos {lvl}", p, r[:, 0].reshape(*p.shape).numpy())


@pytest.mark.parametrize("prompt", ["point", "two_points", "box", "box_and_point"])
def test_single_frame_masks(models, prompt):
    ref_video, ours = models
    image_cfg = transformers.Sam2Config(**{k: v for k, v in tiny_config().items() if k.endswith("_config")})
    ref = transformers.Sam2Model(image_cfg).eval()
    missing, _ = ref.load_state_dict(ref_video.state_dict(), strict=False)
    assert not missing
    pix = preprocess(_frames(1)[0], S)[None]
    pts = {"point": [[60.0, 50.0]], "two_points": [[60.0, 50.0], [100.0, 90.0]],
           "box": None, "box_and_point": [[60.0, 50.0]]}[prompt]
    labels = {"point": [1], "two_points": [1, 0], "box": None, "box_and_point": [1]}[prompt]
    box = [30.0, 20.0, 90.0, 80.0] if "box" in prompt else None
    kw = {}
    if pts is not None:
        kw["input_points"] = torch.tensor([[pts]])
        kw["input_labels"] = torch.tensor([[labels]], dtype=torch.int64)
    if box is not None:
        kw["input_boxes"] = torch.tensor([[box]])
    for multimask in (True, False):
        with torch.no_grad():
            r = ref(pixel_values=_nchw(pix), multimask_output=multimask, **kw)
        feats, _ = ours.get_image_features(mx.array(pix))
        feats[-1] = feats[-1] + ours.no_memory_embedding
        masks, iou, _, score = ours.decode(
            feats,
            points=mx.array([pts]) if pts is not None else None,
            labels=mx.array([labels], dtype=mx.int32) if labels is not None else None,
            boxes=mx.array([box]) if box is not None else None,
            multimask_output=multimask)
        _check(f"{prompt} multimask={multimask} masks", masks, r.pred_masks[:, 0].numpy())
        _check(f"{prompt} multimask={multimask} iou", iou, r.iou_scores[:, 0].numpy())
        _check(f"{prompt} multimask={multimask} object score", score, r.object_score_logits[:, 0].numpy())


@pytest.mark.parametrize("prompt", ["point", "box"])
def test_video_propagation(models, prompt):
    """Prompt frame 0, propagate 4 frames; compare per-frame mask logits at the original resolution."""
    ref, ours = models
    from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession

    frames = _frames(4)
    h, w = frames[0].shape[:2]
    pix = np.stack([preprocess(f, S) for f in frames])
    session = Sam2VideoInferenceSession(video=_nchw(pix), video_height=h, video_width=w, dtype=torch.float32)
    obj = session.obj_id_to_idx(1)
    if prompt == "point":
        points, labels, box = [[70.0, 48.0]], [1], None
        coords, labs = np.array([points], np.float32), np.array([labels], np.int32)
    else:
        points, labels, box = None, None, [28.0, 26.0, 74.0, 70.0]
        coords, labs = np.array([box], np.float32).reshape(1, 2, 2), np.array([[2, 3]], np.int32)
    coords = coords * np.array([S / w, S / h], np.float32)
    session.add_point_inputs(obj, 0, {"point_coords": torch.from_numpy(coords[None]),
                                      "point_labels": torch.from_numpy(labs[None])})
    session.obj_with_new_inputs = [1]
    with torch.no_grad():
        ref(session, frame_idx=0)
        ref_masks = [o.pred_masks for o in ref.propagate_in_video_iterator(session)]
    ref_masks = [F.interpolate(F.interpolate(m, (S, S), mode="bilinear"), (h, w), mode="bilinear")[0, 0].numpy()
                 for m in ref_masks]

    sam = Sam2Video(ours)
    sam.init(frames)
    first = sam.add_prompt(0, points=points, labels=labels, box=box)
    _check(f"{prompt} frame 0 (add_prompt)", first, ref_masks[0])
    got = list(sam.propagate())
    assert [i for i, _ in got] == [0, 1, 2, 3]
    for (i, m), r in zip(got, ref_masks):
        _check(f"{prompt} frame {i}", m, r)


def test_streaming_state_is_bounded(models):
    """Tracked-frame memories older than the attention window are dropped; prompted frames are kept."""
    _, ours = models
    sam = Sam2Video(ours)
    sam.init(_frames(24, 48, 64))
    sam.add_prompt(0, points=[[30, 24]])
    for _ in sam.propagate():
        pass
    assert 0 in sam.cond and len(sam.non_cond) <= sam._keep + 1
    assert min(sam.non_cond) >= 23 - sam._keep


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_runs(models, dtype):
    ref, _ = models
    state = {k: v.numpy() for k, v in ref.state_dict().items()}
    half = model_from_state_dict(ref.config.to_dict(), state, dtype=dtype)
    full = model_from_state_dict(ref.config.to_dict(), state)
    frames = _frames(3)
    outs = []
    for m in (full, half):
        sam = Sam2Video(m)
        sam.init(frames)
        sam.add_prompt(0, points=[[70, 48]])
        outs.append([x for _, x in sam.propagate()])
    for a, b in zip(*outs):
        assert b.dtype == np.float32 and np.isfinite(b).all()
        assert ((a > 0) == (b > 0)).mean() > 0.97


@pytest.mark.weights
def test_pretrained_checkpoint_segments_a_disc():
    """Real SAM 2.1 weights on a synthetic image: a point on a disc should segment the disc."""
    from likeness_capture import models  # noqa: F401
    from likeness_capture.core.weights import resolve

    try:
        resolve("sam2.1-hiera-small")
    except FileNotFoundError as e:
        pytest.skip(str(e))
    sam = Sam2Video.from_pretrained("sam2.1-hiera-small", dtype="float16")
    h, w = 360, 480
    yy, xx = np.mgrid[:h, :w]
    img = np.full((h, w, 3), 40, np.uint8)
    disc = (xx - 240) ** 2 + (yy - 180) ** 2 < 90 ** 2
    img[disc] = (230, 60, 50)
    sam.init([img, np.roll(img, 12, axis=1)])
    m0 = sam.add_prompt(0, points=[[240, 180]]) > 0
    iou = (m0 & disc).sum() / (m0 | disc).sum()
    assert iou > 0.9, iou
    _, m1 = list(sam.propagate())[1]
    disc1 = np.roll(disc, 12, axis=1)
    assert ((m1 > 0) & disc1).sum() / ((m1 > 0) | disc1).sum() > 0.9


@pytest.mark.weights
@pytest.mark.parametrize("name", ["sam2.1-hiera-small", "sam2.1-hiera-large"])
def test_pretrained_matches_transformers(name):
    """Real checkpoints at 1024 px: image features and point-prompt masks against transformers' Sam2Model."""
    from likeness_capture import models  # noqa: F401
    from likeness_capture.core.weights import resolve
    from likeness_capture.models.sam2.convert import load

    try:
        path = resolve(name)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    ref = transformers.Sam2Model.from_pretrained(path, local_files_only=True).eval()
    ours = load(path, dtype="float32")
    h, w = 360, 480
    yy, xx = np.mgrid[:h, :w]
    img = np.stack([xx * 255 / w, yy * 255 / h, np.full_like(xx, 80)], -1).astype(np.uint8)
    img[(xx - 240) ** 2 + (yy - 180) ** 2 < 90**2] = (230, 60, 50)
    pix = preprocess(img, 1024)[None]
    pts = [[512.0, 512.0]]
    with torch.no_grad():
        r = ref(pixel_values=_nchw(pix), input_points=torch.tensor([[pts]]),
                input_labels=torch.tensor([[[1]]], dtype=torch.int64), multimask_output=True)
    feats, _ = ours.get_image_features(mx.array(pix))
    feats[-1] = feats[-1] + ours.no_memory_embedding
    masks, iou, _, score = ours.decode(feats, points=mx.array([pts]), labels=mx.array([[1]], dtype=mx.int32),
                                       multimask_output=True)
    _check(f"{name} pretrained masks", masks, r.pred_masks[:, 0].numpy(), rtol=2e-3)
    _check(f"{name} pretrained iou", iou, r.iou_scores[:, 0].numpy(), rtol=2e-3)
