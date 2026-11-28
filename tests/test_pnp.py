"""PnP pose refinement (ict.pnp): parity with likeness-splat's pnp.ts and ground-truth recovery."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from likeness_capture.ict.model import load_landmark_model
from likeness_capture.ict.pnp import Camera, camera_from_head, focal_from_fov, refine_pose, reprojection_error
from likeness_capture.ict.solver import Similarity
from likeness_capture.ict.synthetic import FACING, euler, head_camera

FIXTURE = Path(__file__).parent / "fixtures" / "ts_parity.json"
W, H = 1280, 720


@pytest.fixture(scope="module")
def lm():
    return load_landmark_model()


@pytest.fixture(scope="module")
def ts():
    return json.loads(FIXTURE.read_text())


def _camera(d: dict) -> Camera:
    return Camera(np.reshape(d["R_wc"], (3, 3)), np.asarray(d["t_wc"], float), d["fx"], d["fy"], d["cx"], d["cy"])


def rotation_error_deg(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))))


def test_focal_from_fov():
    assert focal_from_fov(1280, 90) == pytest.approx(640)
    assert focal_from_fov(1000, 65) == pytest.approx(500 / np.tan(np.radians(32.5)))


def test_refine_pose_matches_typescript(lm, ts):
    p = ts["pnp"]
    points = lm.posed(np.asarray(p["weights"]), np.asarray(ts["identity_true"]))
    cam = refine_pose(_camera(p["start"]), points, np.reshape(p["observed"], (-1, 2)))
    np.testing.assert_allclose(cam.R_wc.reshape(-1), p["result"]["R_wc"], atol=1e-6)
    np.testing.assert_allclose(cam.t_wc, p["result"]["t_wc"], atol=1e-6)


def test_camera_from_head_matches_typescript(ts):
    """headPose (frameBuilder.ts) + cameraFromHead (captureVideo.ts) on the driver's similarities."""
    for fr in ts["driver"]["frames"]:
        sim = Similarity(fr["sim"]["s"], np.reshape(fr["sim"]["R"], (3, 3)), np.asarray(fr["sim"]["t"]))
        cam = camera_from_head(sim, ts["focal"], ts["width"], ts["height"])
        np.testing.assert_allclose(cam.R_wc.reshape(-1), fr["cam_head"]["R_wc"], atol=1e-7)
        np.testing.assert_allclose(cam.t_wc, fr["cam_head"]["t_wc"], atol=1e-7)


@pytest.mark.parametrize("hfov", [40.0, 65.0])
def test_refine_pose_recovers_ground_truth(lm, hfov):
    rng = np.random.default_rng(int(hfov))
    f = focal_from_fov(W, hfov)
    identity = rng.normal(0, 1, lm.n_identity)
    worst_rot, worst_t = 0.0, 0.0
    for _ in range(10):
        w = rng.uniform(0, 0.6, lm.n_expressions) * (rng.uniform(size=lm.n_expressions) < 0.15)
        points = lm.posed(w, identity)
        depth = f * 0.16 / (0.3 * W)
        truth = head_camera(*rng.uniform([-35, -20, -15], [35, 20, 15]),
                            (rng.uniform(-0.05, 0.05), rng.uniform(-0.03, 0.03), depth), f, W, H)
        observed = truth.project(points) + rng.normal(0, 0.5, (lm.count, 2))
        # Start ~8 degrees and a few centimetres off, as likeness's similarity pose can be.
        start = Camera(FACING @ euler(*rng.uniform(-5, 5, 3)) @ FACING.T @ truth.R_wc,
                       truth.t_wc * rng.uniform(0.85, 1.15) + rng.uniform(-0.02, 0.02, 3), f, f, W / 2, H / 2)
        cam = refine_pose(start, points, observed)
        worst_rot = max(worst_rot, rotation_error_deg(cam.R_wc, truth.R_wc))
        worst_t = max(worst_t, float(np.linalg.norm(cam.t_wc - truth.t_wc)))
        assert reprojection_error(cam, points, observed) < 1.0  # ~ the noise
    assert worst_rot < 1.0
    assert worst_t < 0.005


def test_refine_pose_keeps_points_in_front(lm):
    cam = head_camera(0, 0, 0, (0, 0, -0.5), 1000, W, H)  # face behind the camera: nothing to refine
    out = refine_pose(cam, lm.neutral, np.zeros((lm.count, 2)))
    np.testing.assert_array_equal(out.t_wc, cam.t_wc)
