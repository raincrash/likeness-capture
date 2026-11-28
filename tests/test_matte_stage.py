"""matte stage on a synthetic frames folder, with a tiny random-init ViTMatte injected in place of the weights."""

from __future__ import annotations

import numpy as np
import pytest

from likeness_capture.cli import DEFAULTS
from likeness_capture.core.artifacts import read_gray, write_image
from likeness_capture.core.pipeline import STAGES, Context
from likeness_capture.core.weights import resolve
from likeness_capture.models import VITMATTE_SMALL as CARD
from likeness_capture.models.common import to_dtype
from likeness_capture.models.vitmatte import VitDetConfig, VitMatteConfig, VitMatteForImageMatting
from likeness_capture.stages import matte

TINY = VitMatteConfig(
    backbone_config=VitDetConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, num_channels=4, image_size=64,
        pretrain_image_size=32, window_size=4, window_block_indices=[0], residual_block_indices=[1],
        use_relative_position_embeddings=True,
    ),
    hidden_size=32, convstream_hidden_sizes=[8, 8, 8], fusion_hidden_sizes=[8, 8, 8, 8],
)


class Spy:
    """Wraps a model and records the input shapes it was called with."""

    def __init__(self, model):
        self.model, self.shapes = model, []

    def __call__(self, x):
        self.shapes.append(tuple(x.shape))
        return self.model(x)


def _disk(h, w, cy, cx, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r).astype(np.uint8) * 255


def _make_work(tmp_path, h=180, w=240, n=3):
    work = tmp_path / "out" / ".work"
    rng = np.random.default_rng(0)
    for i in range(n):
        write_image(work / "ingest" / "frames" / f"{i:06d}.png", rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        write_image(work / "segment" / "masks" / f"{i:06d}.png", _disk(h, w, h // 2, w // 2 + 5 * i, h // 4))
    return Context(source=tmp_path / "video.mp4", out=tmp_path / "out", cfg=dict(DEFAULTS), log=lambda s: None)


@pytest.fixture
def tiny_model(monkeypatch):
    spy = Spy(VitMatteForImageMatting(TINY))

    def load(name, dtype):
        spy.model.set_dtype(to_dtype(dtype))
        return spy

    monkeypatch.setattr(matte, "_load_model", load)
    return spy


def test_registration():
    st = STAGES["matte"]
    assert st.config_keys == ("matte_model", "trimap_px", "trimap_scale", "dtype")
    assert st.depends == ("segment",)


def test_trimap_band():
    mask = _disk(200, 200, 100, 100, 50)
    r = matte.trimap_radius(12, mask)
    assert r == 2  # 12 px for a 512 px subject -> 2.4 for this 101 px disc
    tri = matte.make_trimap(mask, r)
    assert set(np.unique(tri)) == {0, 128, 255}
    assert tri[100, 100] == 255 and tri[0, 0] == 0
    assert tri[100, 150] == 128 and tri[100, 150 - r - 1] == 255 and tri[100, 150 + r + 1] == 0
    small_head = _disk(1080, 1920, 540, 960, 200)  # 401 px across in a 1920 px frame
    assert matte.trimap_radius(12, small_head) == 9  # scales with the subject, not the frame (would be 45)
    assert matte.trimap_radius(12, np.zeros((1080, 1920), np.uint8)) == 45  # empty mask: frame size


def test_matte_stage_writes_alpha(tmp_path, tiny_model):
    ctx = _make_work(tmp_path)
    summary = matte.run(ctx)
    assert summary["frames"] == 3 and summary["model"] == ctx.cfg["matte_model"]
    assert ctx.licenses.entries[0]["licence"] == "MIT"
    for i in range(3):
        alpha = read_gray(ctx.work / "matte" / "alpha" / f"{i:06d}.png")
        mask = read_gray(ctx.work / "segment" / "masks" / f"{i:06d}.png")
        assert alpha.shape == mask.shape and alpha.dtype == np.uint8
        tri = matte.make_trimap(mask, matte.trimap_radius(ctx.cfg["trimap_px"], mask))
        assert (alpha[tri == 255] == 255).all() and (alpha[tri == 0] == 0).all()
    # The model saw a crop around the band, padded to multiples of 32, in the configured dtype.
    assert all(s[1] % 32 == 0 and s[2] % 32 == 0 and s[3] == 4 for s in tiny_model.shapes)
    assert tiny_model.model.backbone.embeddings.projection.weight.dtype == to_dtype(ctx.cfg["dtype"])


def test_crop_is_smaller_than_large_frame(tmp_path, tiny_model):
    ctx = _make_work(tmp_path, h=1080, w=1920, n=1)
    write_image(ctx.work / "segment" / "masks" / "000000.png", _disk(1080, 1920, 300, 400, 120))
    matte.run(ctx)
    (_, hp, wp, _), = tiny_model.shapes
    r = matte.trimap_radius(ctx.cfg["trimap_px"], _disk(1080, 1920, 300, 400, 120))
    side = 2 * (120 + r) + 1 + 4 * r  # band bbox + 2r margin on each side
    assert hp <= side + 32 and wp <= side + 32


def test_empty_mask_gives_zero_alpha(tmp_path, tiny_model):
    ctx = _make_work(tmp_path, n=1)
    write_image(ctx.work / "segment" / "masks" / "000000.png", np.zeros((180, 240), np.uint8))
    matte.run(ctx)
    assert read_gray(ctx.work / "matte" / "alpha" / "000000.png").max() == 0
    assert tiny_model.shapes == []


def test_none_copies_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(matte, "_load_model", lambda *a: pytest.fail("no model should load"))
    ctx = _make_work(tmp_path)
    ctx.cfg["matte_model"] = "none"
    assert matte.run(ctx)["model"] == "none"
    for i in range(3):
        name = f"{i:06d}.png"
        np.testing.assert_array_equal(
            read_gray(ctx.work / "matte" / "alpha" / name), read_gray(ctx.work / "segment" / "masks" / name)
        )
    assert ctx.licenses.entries == []


def test_missing_weights_raise_instead_of_downloading(tmp_path, monkeypatch):
    def absent(name, filename=None):
        raise FileNotFoundError(name)

    monkeypatch.setattr(matte, "resolve", absent)
    with pytest.raises(FileNotFoundError):
        matte.run(_make_work(tmp_path))


@pytest.mark.weights
def test_pretrained_soft_edges(tmp_path):
    try:
        resolve(CARD.name)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    ctx = _make_work(tmp_path, n=1)
    # A bright disk on a dark background: the matte should keep the disk and drop the background.
    h, w = 180, 240
    disk = _disk(h, w, 90, 120, 50)
    image = np.where(disk[..., None] > 0, 230, 20).astype(np.uint8).repeat(3, axis=-1)
    write_image(ctx.work / "ingest" / "frames" / "000000.png", image)
    write_image(ctx.work / "segment" / "masks" / "000000.png", _disk(h, w, 90, 120, 47))  # mask slightly too small
    matte.run(ctx)
    alpha = read_gray(ctx.work / "matte" / "alpha" / "000000.png").astype(np.float32) / 255
    assert np.abs(alpha - disk / 255).mean() < 0.02
