"""priors stage on a synthetic frames folder, with a tiny random-init Depth Anything injected in place of the weights."""

from __future__ import annotations

import numpy as np
import pytest

from likeness_capture.cli import DEFAULTS
from likeness_capture.core.artifacts import load_array, write_image, write_json
from likeness_capture.core.pipeline import STAGES, Context
from likeness_capture.core.weights import resolve
from likeness_capture.models import DEPTH_ANYTHING_V2_SMALL as CARD
from likeness_capture.models.common import to_dtype
from likeness_capture.models.depth_anything import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config
from likeness_capture.stages import priors

TINY = DepthAnythingConfig(
    backbone_config=Dinov2Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, image_size=56, out_indices=[1, 1, 2, 2],
        reshape_hidden_states=False,
    ),
    reassemble_hidden_size=32, neck_hidden_sizes=[8, 8, 8, 8], fusion_hidden_size=8, head_hidden_size=8,
)
H, W = 120, 200
K = {"fx": 180.0, "fy": 180.0, "cx": 100.0, "cy": 60.0, "width": W, "height": H}


def _make_work(tmp_path, n=2):
    work = tmp_path / "out" / ".work"
    rng = np.random.default_rng(0)
    for i in range(n):
        write_image(work / "ingest" / "frames" / f"{i:06d}.png", rng.integers(0, 256, (H, W, 3), dtype=np.uint8))
    write_json(work / "intrinsics" / "intrinsics.json", K)
    return Context(source=tmp_path / "video.mp4", out=tmp_path / "out", cfg=dict(DEFAULTS), log=lambda s: None)


@pytest.fixture
def tiny_model(monkeypatch):
    model = DepthAnythingForDepthEstimation(TINY)

    def load(name, dtype):
        model.set_dtype(to_dtype(dtype))
        return model

    monkeypatch.setattr(priors, "_load_model", load)
    return model


def test_registration():
    st = STAGES["priors"]
    assert st.config_keys == ("depth_model", "dtype", "mode", "head_crop")
    assert st.depends == ("ingest", "intrinsics", "track")


def test_priors_stage_writes_depth_and_normals(tmp_path, tiny_model):
    ctx = _make_work(tmp_path)
    summary = priors.run(ctx)
    assert summary["frames"] == 2 and summary["model"] == CARD.name
    assert summary["model_input_hw"] == [308, 518]  # 120x200 -> fit width 518 (scale 2.59) -> multiples of 14
    assert ctx.licenses.entries[0]["licence"] == "Apache-2.0"
    for i in range(2):
        depth = load_array(ctx.work / "priors" / "depth", f"{i:06d}")
        normals = load_array(ctx.work / "priors" / "normals", f"{i:06d}")
        assert depth.dtype == np.float16 and depth.shape == (H, W) and (depth >= 0).all()
        assert normals.dtype == np.float16 and normals.shape == (H, W, 3)
        np.testing.assert_allclose(np.linalg.norm(normals.astype(np.float32), axis=-1), 1.0, atol=2e-3)


def test_none_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(priors, "_load_model", lambda *a: pytest.fail("no model should load"))
    ctx = _make_work(tmp_path)
    ctx.cfg["depth_model"] = "none"
    assert priors.run(ctx) == {"skipped": True}
    assert not (ctx.work / "priors" / "depth").exists()


def test_missing_weights_raise_instead_of_downloading(tmp_path, monkeypatch):
    def absent(name, filename=None):
        raise FileNotFoundError(name)

    monkeypatch.setattr(priors, "resolve", absent)
    with pytest.raises(FileNotFoundError):
        priors.run(_make_work(tmp_path))


def test_normals_of_a_tilted_plane():
    """Inverse depth of the plane n . X = c is exactly affine in pixels; the normals must recover n."""
    n_true = np.array([0.3, -0.2, -1.0])
    n_true /= np.linalg.norm(n_true)
    c = -2.0  # n . X = c < 0: the plane faces the camera
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones_like(u)], -1)
    inv_depth = (rays @ n_true) / c  # 1/z
    assert (inv_depth > 0).all()
    normals = priors.normals_from_inverse_depth(inv_depth * 7.0, K["fx"], K["fy"], K["cx"], K["cy"])  # any scale
    np.testing.assert_allclose(normals.reshape(-1, 3), np.broadcast_to(n_true, (H * W, 3)), atol=1e-4)


def test_normals_of_a_fronto_parallel_plane_face_the_camera():
    normals = priors.normals_from_inverse_depth(np.full((H, W), 0.5), K["fx"], K["fy"], K["cx"], K["cy"])
    np.testing.assert_allclose(normals, np.broadcast_to([0, 0, -1], (H, W, 3)), atol=1e-6)


@pytest.mark.weights
def test_pretrained_depth_orders_near_and_far(tmp_path):
    try:
        resolve(CARD.name)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    ctx = _make_work(tmp_path, n=1)
    # A ground plane receding to a horizon: the bottom rows are nearer than the rows near the horizon.
    v, u = np.mgrid[0:H, 0:W]
    checker = ((u // (8 + v // 4)) + (v // 6)) % 2
    image = np.where(v[..., None] < 30, [150, 190, 240], np.where(checker[..., None], [200, 180, 140], [90, 70, 50]))
    write_image(ctx.work / "ingest" / "frames" / "000000.png", image.astype(np.uint8))
    priors.run(ctx)
    depth = load_array(ctx.work / "priors" / "depth", "000000").astype(np.float32)
    assert depth[-10:].mean() > depth[30:40].mean()


def test_avatar_mode_runs_on_the_head_crop(tmp_path, tiny_model):
    """A small face: depth is predicted on the head crop only and is 0 (unknown) outside it."""
    ctx = _make_work(tmp_path)
    write_json(ctx.work / "ingest" / "frames.json", {"width": W, "height": H, "frames": []})
    a = np.linspace(0, 2 * np.pi, 478)
    lm = np.stack([60 + 8 * np.cos(a), 50 + 10 * np.sin(a)], 1).tolist()  # ~16 x 20 px face
    write_json(ctx.work / "track" / "track.json", {"frames": [{"index": 0, "ok": True, "landmarks2d": lm}]})
    summary = priors.run(ctx)
    x0, y0, x1, y1 = summary["roi"]
    assert 40 < x0 < 52 and 68 < x1 < 80 and y1 < H  # around the face, not the full frame
    depth = load_array(ctx.work / "priors" / "depth", "000000").astype(np.float32)
    inside = np.zeros((H, W), bool)
    inside[y0:y1, x0:x1] = True
    assert (depth[~inside] == 0).all() and np.abs(depth[inside]).max() > 0  # random weights: values arbitrary
