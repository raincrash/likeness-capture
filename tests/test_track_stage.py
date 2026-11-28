"""track stage: synthetic MediaPipe output in place of the real model -> track.json."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import make_ctx
from test_intrinsics import H, W, fake_ingest, fake_mediapipe

from likeness_capture.core import pipeline
from likeness_capture.ict.model import load_landmark_model
from likeness_capture.ict.pnp import focal_from_fov
from likeness_capture.ict.synthetic import talking_head
from likeness_capture.ict.tracker import Intrinsics, track_faces
from likeness_capture.stages import intrinsics, track

HFOV = 60.0


@pytest.fixture(scope="module")
def lm():
    return load_landmark_model()


@pytest.fixture(scope="module")
def clip(lm):
    identity = np.random.default_rng(11).normal(0, 1, lm.n_identity)
    return talking_head(lm, 150, HFOV, W, H, identity, noise_px=0.3, seed=11)


def rotation_error_deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))))


def test_track_faces_recovers_cameras_and_weights(lm, clip):
    dets, cams, weights = clip
    f = focal_from_fov(W, HFOV)
    out = track_faces(lm, dets, [k / 30 for k in range(len(dets))], list(range(len(dets))), W, H,
                      Intrinsics(f, f, W / 2, H / 2))
    frames = out["frames"]
    assert all(fr["ok"] for fr in frames)
    rot = [rotation_error_deg(np.reshape(fr["R_wc"], (3, 3)), c.R_wc) for fr, c in zip(frames, cams)]
    trans = [np.linalg.norm(np.asarray(fr["t_wc"]) - c.t_wc) for fr, c in zip(frames, cams)]
    mae = np.mean([np.abs(np.asarray(fr["weights"]) - w).mean() for fr, w in zip(frames, weights)])
    # The shape is estimated (identity and expressions), so the cameras carry its error.
    assert np.median(rot) < 1.0 and max(rot) < 3.0
    assert np.median(trans) < 0.005 and max(trans) < 0.01
    assert mae < 0.04
    jaw = lm.expression_names.index("jawOpen")
    assert np.abs(np.array([fr["weights"][jaw] for fr in frames]) - np.array([w[jaw] for w in weights])).mean() < 0.08


def test_track_stage_writes_track_json(tmp_path, monkeypatch, lm, clip):
    dets = list(clip[0])
    dets[100] = None  # MediaPipe lost the face for a frame
    ctx = make_ctx(tmp_path, hfov=HFOV)
    fake_ingest(ctx, len(dets))
    seen = fake_mediapipe(monkeypatch, tmp_path, dets)
    intrinsics.run(ctx)
    summary = track.run(ctx)
    assert seen == sorted(seen) and len(seen) == len(dets)  # every frame, in order, ms timestamps

    data = json.loads((ctx.work / "track" / "track.json").read_text())
    assert data["expression_names"] == lm.expression_names and len(data["identity"]) == lm.n_identity
    frames = data["frames"]
    assert [fr["index"] for fr in frames] == list(range(len(dets)))
    for fr in frames:
        assert len(fr["R_wc"]) == 9 and len(fr["t_wc"]) == 3 and len(fr["weights"]) == 57
        assert np.shape(fr["landmarks2d"]) == (478, 2)
    assert not frames[100]["ok"] and sum(fr["ok"] for fr in frames) == len(dets) - 1
    np.testing.assert_allclose(frames[0]["landmarks2d"], dets[0].pixels(W, H), atol=0.01)
    assert summary["faces"] == summary["ok"] == len(dets) - 1 and summary["reproj_px"] < 5
    assert {e["name"] for e in ctx.licenses.entries} == {"mediapipe-face-landmarker", "ict-facekit"}


def test_track_needs_the_mediapipe_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LIKENESS_CAPTURE_WEIGHTS", str(tmp_path / "empty"))
    ctx = make_ctx(tmp_path)
    fake_ingest(ctx, 2)
    with pytest.raises(FileNotFoundError, match="likeness-capture fetch mediapipe-face-landmarker"):
        track.run(ctx)


def test_registration():
    st = pipeline.STAGES["track"]
    assert st.config_keys == ("mode", "track_smoothing") and st.depends == ("ingest", "intrinsics")
    assert st.enabled({"mode": "avatar"}) and not st.enabled({"mode": "scene"})
    st = pipeline.STAGES["intrinsics"]
    assert st.config_keys == ("intrinsics", "hfov", "mode") and st.depends == ("ingest",)


def test_identity_refit_skips_held_out_frames(lm, clip, monkeypatch):
    """Held-out frames are tracked (they need cameras) but must not shape the identity."""
    from likeness_capture.ict import tracker
    from likeness_capture.ict.fit import observed_landmarks

    dets = clip[0][:40]
    held = [i % 2 == 1 for i in range(len(dets))]
    used = []
    real = tracker.refine_identity_2d

    def spy(cams, lm_, weights, observed, *a, **k):
        used.extend(observed)
        return real(cams, lm_, weights, observed, *a, **k)

    monkeypatch.setattr(tracker, "refine_identity_2d", spy)
    f = focal_from_fov(W, HFOV)
    out = track_faces(lm, dets, [k / 30 for k in range(len(dets))], list(range(len(dets))), W, H,
                      Intrinsics(f, f, W / 2, H / 2), holdout=held)
    held_obs = [observed_landmarks(lm, d.pixels(W, H)) for d, h in zip(dets, held) if h]
    assert len(used) == 20 and not any(np.array_equal(u, o) for u in used for o in held_obs)
    assert all(fr["ok"] for fr in out["frames"])  # held-out frames still get cameras
