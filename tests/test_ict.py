"""ICT-FaceKit loading and evaluation (ict.model), and the MediaPipe conventions around it."""

from __future__ import annotations

import numpy as np
import pytest

from likeness_capture.ict.driver import blendshape_sources, mediapipe_name
from likeness_capture.ict.mediapipe_face import MEDIAPIPE_BLENDSHAPES, FaceDetection
from likeness_capture.ict.model import load_ict, load_landmark_model


@pytest.fixture(scope="module")
def ict():
    return load_ict()


@pytest.fixture(scope="module")
def lm():
    return load_landmark_model()


def test_shapes(ict, lm):
    assert ict.neutral.shape == (26719, 3) and ict.tris.shape == (52220, 3)
    assert ict.expressions.shape == (57, 26719, 3) and ict.identities.shape == (20, 26719, 3)
    assert lm.count == 468 and lm.expressions.shape == (57, 468, 3) and lm.identities.shape == (20, 468, 3)
    assert lm.expression_names == ict.expression_names
    # Metres, y up, face towards +z: the nose tip (MediaPipe 1) is the frontmost point, the forehead (10) above it.
    i = {int(mp): l for l, mp in enumerate(lm.mp_index)}
    assert lm.neutral[i[1], 2] == pytest.approx(lm.neutral[:, 2].max(), abs=0.01)
    assert lm.neutral[i[10], 1] > lm.neutral[i[1], 1] + 0.05
    assert 0.12 < np.ptp(lm.neutral[:, 0]) < 0.2  # face width in metres


def test_landmark_model_from_mesh_matches_lite_file(ict, lm):
    """IctModel.landmark_model() (likeness's LandmarkModel.fromIct) equals ict-landmarks.bin."""
    derived = ict.landmark_model()
    np.testing.assert_array_equal(derived.mp_index, lm.mp_index)
    np.testing.assert_allclose(derived.neutral, lm.neutral, atol=1e-7)
    np.testing.assert_allclose(derived.expressions, lm.expressions, atol=1e-7)
    np.testing.assert_allclose(derived.identities, lm.identities, atol=1e-7)


def test_evaluate_is_linear_and_consistent_with_landmarks(ict, lm):
    rng = np.random.default_rng(0)
    identity = rng.normal(0, 1, 20)
    w = rng.uniform(0, 1, 57) * (rng.uniform(size=57) < 0.2)
    verts = ict.evaluate(w, identity)
    expected = ict.neutral + np.einsum("i,ivc->vc", identity, ict.identities) + np.einsum("e,evc->vc", w, ict.expressions)
    np.testing.assert_allclose(verts, expected, atol=1e-6)
    np.testing.assert_allclose(ict.sample_landmarks(verts), lm.posed(w, identity), atol=1e-6)
    batch = ict.evaluate(np.stack([w, 0 * w]), identity)
    assert batch.shape == (2, 26719, 3)
    np.testing.assert_allclose(batch[1], ict.base(identity), atol=1e-7)


def test_normals_match_stored(ict):
    n = ict.compute_normals(ict.neutral)
    dots = (n * ict.normals).sum(1) / np.linalg.norm(ict.normals, axis=1)
    assert np.median(dots) > 0.99


def test_part_triangles(ict):
    face = ict.part_triangles(["face"])
    assert face[0] == 0 and len(face) == ict.parts["face"]["tris"][1]
    with pytest.raises(KeyError):
        ict.part_triangles(["tail"])


def test_blendshape_mapping(lm):
    assert mediapipe_name("browDown_L") == "browDownLeft" and mediapipe_name("jawOpen") == "jawOpen"
    src = dict(zip(lm.expression_names, blendshape_sources(lm.expression_names)))
    assert src["mouthSmile_R"] == "mouthSmileRight"
    assert src["browInnerUp_L"] == src["browInnerUp_R"] == "browInnerUp"  # ICT splits it, MediaPipe doesn't
    assert src["cheekPuff_L"] == "cheekPuff"
    assert src["PupilDilate_L"] is None and src["cheekRaiser_R"] is None
    # Every MediaPipe score except "_neutral" drives some ICT shape.
    assert set(MEDIAPIPE_BLENDSHAPES[1:]) == {s for s in src.values() if s}


def test_detection_conventions():
    n = np.zeros((478, 3))
    n[0] = [0.75, 0.25, -0.1]  # right of and above the centre, nearer than average
    d = FaceDetection(n, {})
    np.testing.assert_allclose(d.pixels(400, 200)[0], [300, 50])
    np.testing.assert_allclose(d.points(400, 200)[0], [100, 50, 40])  # x right, y up, z towards the camera
