"""Expression and identity fits (ict.fit, ict.driver): parity with the TypeScript and ground-truth recovery."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from likeness_capture.ict.driver import CAPTURE_DRIVE, FaceDriver
from likeness_capture.ict.fit import MOUTH_SHAPES, fit_expressions, refine_frame
from likeness_capture.ict.model import load_landmark_model
from likeness_capture.ict.pnp import Camera, focal_from_fov
from likeness_capture.ict.solver import similarity
from likeness_capture.ict.synthetic import head_camera, render_detection, talking_head

FIXTURE = Path(__file__).parent / "fixtures" / "ts_parity.json"


@pytest.fixture(scope="module")
def lm():
    return load_landmark_model()


@pytest.fixture(scope="module")
def ts():
    return json.loads(FIXTURE.read_text())


def _camera(d: dict) -> Camera:
    return Camera(np.reshape(d["R_wc"], (3, 3)), np.asarray(d["t_wc"], float), d["fx"], d["fy"], d["cx"], d["cy"])


def test_fit_expressions_matches_typescript(lm, ts):
    q = ts["fit"]
    w = fit_expressions(_camera(q["camera"]), lm, lm.expression_names, np.asarray(q["prior"]),
                        np.reshape(q["observed"], (-1, 2)), np.asarray(ts["identity_true"]))
    np.testing.assert_allclose(w, q["result"], atol=1e-5)


def test_driver_and_refine_frame_match_typescript(lm, ts):
    """likeness's FaceDriver with likeness-splat's capture options, fitIdentity() after calibration, and
    refineFrame (camera from head pose, PnP, mouth refit, PnP), frame by frame."""
    W, H, f = ts["width"], ts["height"], ts["focal"]
    identity = np.asarray(ts["identity_true"])
    driver = FaceDriver(lm)
    driver.calibrate()
    fitted = None
    for fr in ts["driver"]["frames"]:
        truth = Camera(np.reshape(fr["R_wc_true"], (3, 3)), np.asarray(fr["t_wc_true"]), f, f, W / 2, H / 2)
        det = render_detection(lm, truth, np.asarray(fr["weights_true"]), identity, W, H)
        driver.update(det.points(W, H), fr["blendshapes"], CAPTURE_DRIVE, fr["t"])
        if driver.calibrated and fitted is None:
            fitted = driver.fit_identity()
            np.testing.assert_allclose(fitted, ts["driver"]["identity_fit"], atol=1e-4)
        np.testing.assert_allclose(driver.weights, fr["weights"], atol=1e-4)
        np.testing.assert_allclose(driver.last_sim.s, fr["sim"]["s"], rtol=1e-5)
        np.testing.assert_allclose(driver.last_sim.R.reshape(-1), fr["sim"]["R"], atol=1e-5)
        cam, w = refine_frame(driver.last_sim, f, lm, lm.expression_names, driver.weights, driver.identity,
                              det.pixels(W, H)[lm.mp_index], W, H, fit_mouth=True)
        np.testing.assert_allclose(cam.R_wc.reshape(-1), fr["cam_refined"]["R_wc"], atol=1e-5)
        np.testing.assert_allclose(cam.t_wc, fr["cam_refined"]["t_wc"], atol=1e-6)
        np.testing.assert_allclose(w, fr["weights_refined"], atol=1e-4)
    assert fitted is not None


def test_fit_expressions_recovers_mouth_weights(lm):
    """Through the true camera, a weak prior lets the 2D fit find the mouth and jaw weights."""
    rng = np.random.default_rng(3)
    W, H = 1280, 720
    f = focal_from_fov(W, 60)
    identity = rng.normal(0, 1, lm.n_identity)
    names = lm.expression_names
    mouth = [names.index(s) for s in MOUTH_SHAPES]
    errs, errs_prior = [], []
    for _ in range(5):
        w = np.zeros(len(names))
        for s, hi in [("jawOpen", 0.6), ("mouthSmile_L", 0.5), ("mouthSmile_R", 0.5), ("mouthFunnel", 0.4),
                      ("mouthLowerDown_L", 0.4), ("mouthLowerDown_R", 0.4), ("mouthUpperUp_L", 0.3)]:
            w[names.index(s)] = rng.uniform(0, hi)
        cam = head_camera(*rng.uniform(-20, 20, 3), (0, 0, 0.45), f, W, H)
        observed = cam.project(lm.posed(w, identity)) + rng.normal(0, 0.3, (lm.count, 2))
        prior = w.copy()
        prior[mouth] = np.clip(w[mouth] + rng.normal(0, 0.15, len(mouth)), 0, 1)
        fit = fit_expressions(cam, lm, names, prior, observed, identity, prior=20.0, iterations=30)
        errs.append(np.abs(fit[mouth] - w[mouth]).mean())
        errs_prior.append(np.abs(prior[mouth] - w[mouth]).mean())
        np.testing.assert_array_equal(np.delete(fit, mouth), np.delete(prior, mouth))  # other shapes untouched
    assert np.mean(errs) < 0.03 < np.mean(errs_prior)


def test_driver_identity_fit(lm):
    """fit_identity on a calibrated neutral face brings the landmark model close to the true face shape.

    The face is small in the image here: likeness fits identity to MediaPipe's pseudo-3D landmarks (pixels
    plus relative depth) with a similarity, which can't absorb perspective; on a close face (35 % of the
    image width) it recovers little of the shape.
    """
    W, H = 1280, 720
    identity = np.random.default_rng(5).normal(0, 1, lm.n_identity)
    dets, _, _ = talking_head(lm, 45, 60, W, H, identity, face_width=0.1, noise_px=0.1)
    driver = FaceDriver(lm)
    driver.calibrate(45)
    for k, d in enumerate(dets):
        driver.update(d.points(W, H), d.blendshapes, CAPTURE_DRIVE, k / 30)
    assert driver.calibrated
    coeffs = driver.fit_identity()

    def shape_err(base):  # mm, after removing the similarity (the fit only sees shape)
        truth = lm.base(identity)
        sim = similarity(base, truth, np.ones(lm.count), np.arange(lm.count))
        return 1000 * np.sqrt(((sim.apply(base) - truth) ** 2).sum(1).mean())

    assert shape_err(lm.base(coeffs)) < 0.5 * shape_err(lm.base())
    np.testing.assert_allclose(driver.base_lm, lm.base(coeffs))
