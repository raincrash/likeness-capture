"""intrinsics stage and the face-based field-of-view search (ict.fit.estimate_hfov)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import make_ctx

from likeness_capture.core.artifacts import frame_name, write_image, write_json
from likeness_capture.ict import mediapipe_face
from likeness_capture.ict.driver import blendshape_sources, source_scores
from likeness_capture.ict.fit import estimate_hfov, observed_landmarks
from likeness_capture.ict.model import load_landmark_model
from likeness_capture.ict.synthetic import talking_head
from likeness_capture.stages import intrinsics

W, H = 1280, 720


@pytest.fixture(scope="module")
def lm():
    return load_landmark_model()


def fake_ingest(ctx, n: int, fps: float = 30.0) -> None:
    """ingest/frames.json for an n-frame W x H clip (tiny placeholder images: MediaPipe is faked)."""
    d = ctx.dir("ingest")
    frames = []
    for i in range(n):
        write_image(d / "frames" / frame_name(i), np.zeros((4, 4, 3), np.uint8))
        frames.append({"index": i, "file": frame_name(i), "source_index": i, "time": round(i / fps, 6), "sharpness": 1.0})
    write_json(d / "frames.json", {"fps": fps, "width": W, "height": H, "source_frames": n, "frames": frames})


def fake_mediapipe(monkeypatch, tmp_path, detections, fps: float = 30.0) -> list[float]:
    """Replaces MediaPipe with ``detections`` (looked up by frame time) and provides a dummy .task file."""
    weights = tmp_path / "weights"
    (weights / "mediapipe-face-landmarker").mkdir(parents=True)
    (weights / "mediapipe-face-landmarker" / "face_landmarker.task").write_bytes(b"")
    monkeypatch.setenv("LIKENESS_CAPTURE_WEIGHTS", str(weights))
    seen: list[float] = []

    def detect_frames(model_path, images, times_ms):
        assert model_path.name == "face_landmarker.task"
        for img, t in zip(images, times_ms, strict=True):
            assert img.ndim == 3
            seen.append(t)
            yield detections[int(round(t * fps / 1000))]

    monkeypatch.setattr(mediapipe_face, "detect_frames", detect_frames)
    return seen


@pytest.mark.parametrize("hfov", [40.0, 70.0])
def test_estimate_hfov_recovers_fov(lm, hfov):
    identity = np.random.default_rng(int(hfov)).normal(0, 1, lm.n_identity)
    dets, _, truth_w = talking_head(lm, 300, hfov, W, H, identity, noise_px=0.5, seed=int(hfov))
    pick = np.linspace(0, 299, 30).astype(int)
    observed = [observed_landmarks(lm, dets[i].pixels(W, H)) for i in pick]
    fit = estimate_hfov(lm, observed, [truth_w[i] for i in pick], W, H)
    assert abs(fit.hfov_deg - hfov) < 3.0
    assert fit.rms_px < 1.5 and fit.n_frames == 30
    # The search curve has its minimum at the answer.
    assert min(fit.curve, key=lambda c: c[1])[0] == pytest.approx(fit.hfov_deg)


def test_fixed_and_scene_default(tmp_path):
    ctx = make_ctx(tmp_path, hfov=50.0, intrinsics="fixed")
    fake_ingest(ctx, 3)
    out = intrinsics.run(ctx)
    rec = json.loads((ctx.work / "intrinsics" / "intrinsics.json").read_text())
    assert out["method"] == rec["method"] == "fixed"
    assert rec["fx"] == pytest.approx(640 / np.tan(np.radians(25))) and rec["fy"] == rec["fx"]
    assert (rec["cx"], rec["cy"], rec["width"], rec["height"], rec["hfov_deg"]) == (640, 360, W, H, 50.0)

    ctx = make_ctx(tmp_path / "scene", mode="scene")
    fake_ingest(ctx, 3)
    assert intrinsics.run(ctx) == {"hfov_deg": 60.0, "fx": round(640 / np.tan(np.radians(30)), 1), "method": "default"}

    with pytest.raises(ValueError, match="hfov"):
        ctx = make_ctx(tmp_path / "nofov", intrinsics="fixed")
        fake_ingest(ctx, 3)
        intrinsics.run(ctx)


def test_face_estimate_in_avatar_mode(tmp_path, monkeypatch, lm):
    """auto in avatar mode: MediaPipe on ~30 frames spread over the clip, FOV within 3 degrees."""
    n, hfov = 240, 55.0
    identity = np.random.default_rng(7).normal(0, 1, lm.n_identity)
    dets, _, _ = talking_head(lm, n, hfov, W, H, identity, noise_px=0.5, seed=7)
    ctx = make_ctx(tmp_path)  # DEFAULTS: mode avatar, intrinsics auto
    fake_ingest(ctx, n)
    seen = fake_mediapipe(monkeypatch, tmp_path, dets)
    out = intrinsics.run(ctx)
    rec = json.loads((ctx.work / "intrinsics" / "intrinsics.json").read_text())
    assert rec["method"] == out["method"] == "face"
    assert abs(rec["hfov_deg"] - hfov) < 3.0
    assert rec["confident"], rec["rms_rise"]  # a 55 degree lens pins the focal length down
    assert len(seen) == intrinsics.FACE_FRAMES and seen == sorted(seen) and seen[0] == 0 and seen[-1] == pytest.approx((n - 1) / 30 * 1000)
    assert {e["name"] for e in ctx.licenses.entries} == {"mediapipe-face-landmarker", "ict-facekit"}


def test_face_estimate_falls_back_without_faces(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path, intrinsics="face", mode="scene")
    fake_ingest(ctx, 40)
    fake_mediapipe(monkeypatch, tmp_path, [None] * 40)
    out = intrinsics.run(ctx)
    assert out["method"] == "default" and out["hfov_deg"] == 65.0


def test_estimate_from_detections_uses_scores(lm):
    """The stage's expression weights are MediaPipe's raw scores mapped to ICT."""
    dets, _, truth_w = talking_head(lm, 60, 60, W, H, np.zeros(lm.n_identity))
    sources = blendshape_sources(lm.expression_names)
    w = source_scores(sources, dets[59].blendshapes)
    np.testing.assert_allclose(w[[n is not None for n in sources]], truth_w[59][[n is not None for n in sources]])
    assert intrinsics.estimate_from_detections([None] * 10 + dets[:4], W, H) is None


def test_flat_cost_is_not_confident():
    """A nearly flat cost curve (long lens) is flagged; a sharp one is not."""
    flat = [(h, 3.6 + 0.001 * abs(np.log(h / 25))) for h in np.geomspace(8, 100, 16)]
    sharp = [(h, 1.0 + 2.0 * abs(np.log(h / 55))) for h in np.geomspace(8, 100, 16)]
    assert intrinsics.fov_sharpness(flat, 25.0, 3.6) < intrinsics.MIN_RMS_RISE
    assert intrinsics.fov_sharpness(sharp, 55.0, 1.0) > intrinsics.MIN_RMS_RISE


def test_fov_frames_skip_held_out_frames(tmp_path, monkeypatch, lm):
    n = 120
    dets, _, _ = talking_head(lm, n, 55.0, W, H, np.random.default_rng(3).normal(0, 1, lm.n_identity), seed=3)
    ctx = make_ctx(tmp_path)
    fake_ingest(ctx, n)
    meta = json.loads((ctx.work / "ingest" / "frames.json").read_text())
    for f in meta["frames"]:
        f["holdout"] = f["index"] % 3 == 0
    write_json(ctx.work / "ingest" / "frames.json", meta)
    seen = fake_mediapipe(monkeypatch, tmp_path, dets)
    intrinsics.run(ctx)
    assert len(seen) == intrinsics.FACE_FRAMES and all(round(t * 30 / 1000) % 3 for t in seen)
