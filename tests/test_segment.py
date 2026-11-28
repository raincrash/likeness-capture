"""segment stage: prompts, propagation order, re-prompting, mask files and licence bookkeeping.

The stage runs end to end on a tiny random-init MLX SAM 2 (no weights, no torch); the prompt logic is tested
against a scripted fake predictor.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from likeness_capture.core.artifacts import read_gray, write_image
from likeness_capture.core.licenses import ModelCard
from likeness_capture.core.weights import REGISTRY
from likeness_capture.models.sam2 import Sam2Config, Sam2VideoModel
from likeness_capture.stages import segment

from conftest import make_ctx

H, W, N = 72, 96, 6


def tiny_model() -> Sam2VideoModel:
    cfg = Sam2Config.from_dict(dict(
        vision_config=dict(
            backbone_config=dict(hidden_size=16, embed_dim_per_stage=[16, 32, 64, 128],
                                 num_attention_heads_per_stage=[1, 2, 4, 8], blocks_per_stage=[1, 1, 2, 1],
                                 global_attention_blocks=[3], image_size=[64, 64]),
            backbone_channel_list=[128, 64, 32, 16], backbone_feature_sizes=[[16, 16], [8, 8], [4, 4]],
            fpn_hidden_size=128),
        prompt_encoder_config=dict(hidden_size=128, image_size=64),
        mask_decoder_config=dict(hidden_size=128, mlp_dim=128, iou_head_hidden_dim=128),
        image_size=64, memory_attention_hidden_size=128, memory_attention_num_layers=1,
        memory_attention_feed_forward_hidden_size=128, memory_attention_rope_feat_sizes=[4, 4],
        memory_encoder_hidden_size=128, mask_downsampler_embed_dim=128, memory_fuser_embed_dim=128,
        memory_fuser_intermediate_dim=128))
    return Sam2VideoModel(cfg)


def _landmarks(cx: float, cy: float) -> list[list[float]]:
    """478 points on an ellipse 40 x 50 px around (cx, cy); point 1 (nose tip) at the centre, point 10 (forehead top) at the top."""
    a = np.linspace(0, 2 * np.pi, 478)
    pts = np.stack([cx + 20 * np.cos(a), cy + 25 * np.sin(a)], 1)
    pts[1] = (cx, cy)
    pts[10] = (cx, cy - 25)  # forehead top
    return pts.tolist()


@pytest.fixture
def work(tmp_path):
    ctx = make_ctx(tmp_path, dtype="float32")
    for i in range(N):
        img = np.full((H, W, 3), 30, np.uint8)
        img[20:60, 30 + i:70 + i] = 220
        write_image(ctx.work / "ingest" / "frames" / f"{i:06d}.png", img)
    track = {"frames": [{"index": i, "ok": i >= 2, "landmarks2d": _landmarks(50 + i, 40) if i >= 2 else []}
                        for i in range(N)]}
    (ctx.dir("track") / "track.json").write_text(json.dumps(track))
    return ctx


def test_parse_prompt():
    assert segment.parse_prompt("12, 34") == {"points": [[12.0, 34.0]], "labels": [1]}
    assert segment.parse_prompt("50,40,10,20") == {"box": [10.0, 20.0, 50.0, 40.0]}
    with pytest.raises(ValueError):
        segment.parse_prompt("1,2,3")


def test_head_prompt_covers_hair_not_shoulders():
    p = segment.head_prompt(_landmarks(100, 100), 400, 300)
    x0, y0, x1, y1 = p["box"]
    nose, hair = p["points"]
    assert nose == [100.0, 100.0] and p["labels"] == [1, 1]
    assert hair[1] < 75  # second click above the forehead top (hair or scalp)
    assert y0 == pytest.approx(75 - 0.6 * 50, abs=0.01)  # 60 % of the face height above the brow
    assert x0 == pytest.approx(80 - 0.15 * 40, abs=0.01) and x1 == pytest.approx(120 + 0.15 * 40, abs=0.01)
    assert y1 == pytest.approx(125 + 0.35 * 50, abs=0.01)  # jaw line and upper neck, not shoulders
    assert segment.head_prompt(_landmarks(5, 5), 400, 300)["box"][:2] == [0.0, 0.0]  # clipped


@pytest.mark.parametrize("mode,prompt", [("avatar", "auto"), ("scene", "auto"), ("avatar", "40,30"),
                                         ("scene", "30,20,70,60")])
def test_stage_writes_binary_masks(work, monkeypatch, mode, prompt):
    monkeypatch.setattr(segment, "_load_model", lambda name, dtype: tiny_model())
    work.cfg.update(mode=mode, prompt=prompt)
    summary = segment.run(work)
    masks = sorted((work.work / "segment" / "masks").glob("*.png"))
    assert [m.name for m in masks] == [f"{i:06d}.png" for i in range(N)]
    for m in masks:
        a = read_gray(m)
        assert a.shape == (H, W) and set(np.unique(a)) <= {0, 255}
    assert summary["frames"] == N and 0.0 <= summary["mean_area"] <= 1.0
    assert summary["prompt_frame"] == (2 if (mode, prompt) == ("avatar", "auto") else 0)
    assert work.licenses.entries[-1]["name"] == work.cfg["segment_model"]


def test_missing_weights_raise(work, monkeypatch, tmp_path):
    monkeypatch.setenv("LIKENESS_CAPTURE_WEIGHTS", str(tmp_path / "none"))
    monkeypatch.setitem(REGISTRY, "sam-absent", ModelCard("sam-absent", "Apache-2.0", "x", weights="nobody/absent"))
    work.cfg["segment_model"] = "sam-absent"
    with pytest.raises(FileNotFoundError, match="likeness-capture fetch sam-absent"):
        segment.run(work)


def test_noncommercial_model_needs_opt_in(work, monkeypatch):
    monkeypatch.setitem(REGISTRY, "sam-nc", ModelCard("sam-nc", "CC-BY-NC-4.0", "x"))
    work.cfg["segment_model"] = "sam-nc"
    with pytest.raises(PermissionError):
        segment.run(work)


class FakeSam:
    """Scripted predictor: full masks, except frames in ``lost`` come back empty until re-prompted."""

    def __init__(self, lost=()):
        self.lost, self.calls = set(lost), []

    def init(self, frames):
        self.n = len(frames)

    def add_prompt(self, t, **kw):
        self.calls.append(("prompt", t))
        return np.ones((4, 4))

    def propagate(self, start=None, reverse=False):
        order = range(start, -1, -1) if reverse else range(start, self.n)
        for t in order:
            self.calls.append(("track", t))
            yield t, -np.ones((4, 4)) if t in self.lost else np.ones((4, 4))


def test_propagates_backwards_then_forwards_and_reprompts(tmp_path):
    sam = FakeSam(lost={1, 7, 8})
    asked = []

    def reprompt(t):
        asked.append(t)
        return {"box": [0, 0, 1, 1]} if t != 1 else None  # the tracker missed frame 1

    summary = segment.segment_frames(sam, [tmp_path] * 10, tmp_path / "m", 3, {"points": [[1, 1]]}, reprompt,
                                     log=lambda s: None)
    tracked = [t for kind, t in sam.calls if kind == "track"]
    assert tracked == [3, 2, 1, 0, 4, 5, 6, 7, 8, 9]
    assert asked == [1, 7]  # frame 8 is within MIN_REPROMPT_GAP of 7, so it is not re-prompted
    assert summary["reprompted"] == [7]
    assert read_gray(tmp_path / "m" / "000007.png").max() == 255  # recovered by the re-prompt
    assert read_gray(tmp_path / "m" / "000001.png").max() == 0


def test_input_mask_takes_the_largest_non_black_region():
    img = np.zeros((60, 80, 3), np.uint8)
    img[10:50, 20:60] = 180           # the subject
    img[25:30, 35:40] = 0             # a dark hole inside it (pupil, nostril) is filled
    img[2:4, 2:4] = 200               # a speck elsewhere is dropped
    m = segment.input_mask(img) > 0
    assert m[30, 40] and m[27, 37] and not m[3, 3] and m.sum() == 40 * 40


def test_input_mask_subject_in_the_corner():
    """A subject touching pixel (0, 0) must not turn the whole background into a filled "hole"."""
    img = np.zeros((60, 80, 3), np.uint8)
    img[:30, :40] = 180
    img[10:15, 10:15] = 0  # an enclosed hole is still filled
    m = segment.input_mask(img) > 0
    assert m[:30, :40].all() and m.sum() == 30 * 40


def test_sam2_video_closes_its_reader_thread():
    from likeness_capture.models.sam2 import Sam2Video

    with Sam2Video(tiny_model()) as sam:
        assert not sam._pool._shutdown
    assert sam._pool._shutdown
