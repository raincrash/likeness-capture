"""Synthetic MediaPipe observations of the ICT landmark model, for tests and benchmarks.

A known identity, expression and camera are rendered into a :class:`FaceDetection` as MediaPipe would
report it: normalized image landmarks (x, y) and a relative depth z in units of the image width, plus
blendshape scores. MediaPipe's 10 iris landmarks (468..477) have no ICT counterpart; they copy the upper
eyelid points so the array has the full 478 rows.
"""

from __future__ import annotations

import numpy as np

from .driver import blendshape_sources
from .mediapipe_face import MEDIAPIPE_BLENDSHAPES, N_LANDMARKS, FaceDetection
from .model import LandmarkModel
from .pnp import Camera, focal_from_fov

#: OpenCV camera rotation of a face looking straight into the camera (model y up -> image y down).
FACING = np.diag([1.0, -1.0, -1.0])


def euler(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Head rotation (model frame): yaw about y, pitch about x, roll about z, applied roll-pitch-yaw."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def head_camera(
    yaw: float, pitch: float, roll: float, t: tuple[float, float, float], f: float, width: int, height: int
) -> Camera:
    """Camera viewing a head turned by (yaw, pitch, roll) degrees with its model origin at camera point t."""
    return Camera(FACING @ euler(yaw, pitch, roll), np.asarray(t, float), f, f, width / 2, height / 2)


def ict_to_blendshapes(lm: LandmarkModel, weights: np.ndarray) -> dict[str, float]:
    """MediaPipe scores that ICT weights correspond to (split ICT shapes average into one score)."""
    sums: dict[str, list[float]] = {}
    for src, w in zip(blendshape_sources(lm.expression_names), weights):
        if src:
            sums.setdefault(src, []).append(float(w))
    return {n: float(np.mean(sums[n])) if n in sums else 0.0 for n in MEDIAPIPE_BLENDSHAPES}


def render_detection(
    lm: LandmarkModel, cam: Camera, weights: np.ndarray, identity: np.ndarray | None, width: int, height: int,
    noise_px: float = 0.0, rng: np.random.Generator | None = None,
) -> FaceDetection:
    """The FaceDetection MediaPipe would ideally return for this face and camera (pixel noise optional)."""
    P = lm.posed(weights, identity)
    X = P @ cam.R_wc.T + cam.t_wc  # (L, 3) camera space
    uv = cam.project(P)
    if noise_px:
        uv = uv + (rng or np.random.default_rng(0)).normal(0, noise_px, uv.shape)
    zmean = X[:, 2].mean()
    z = (X[:, 2] - zmean) / zmean * cam.fx / width  # relative depth in width units, smaller = nearer
    norm = np.zeros((N_LANDMARKS, 3))
    norm[lm.mp_index] = np.column_stack([uv[:, 0] / width, uv[:, 1] / height, z])
    norm[468:473] = norm[159]  # iris placeholders: left upper eyelid
    norm[473:478] = norm[386]  # right upper eyelid
    return FaceDetection(norm, ict_to_blendshapes(lm, weights))


def talking_head(
    lm: LandmarkModel, n: int, hfov_deg: float, width: int, height: int, identity: np.ndarray,
    fps: float = 30.0, neutral_s: float = 1.5, face_width: float = 0.35, noise_px: float = 0.3, seed: int = 0,
) -> tuple[list[FaceDetection], list[Camera], list[np.ndarray]]:
    """A clip of a head turning (yaw +-20, pitch +-8, roll +-5 degrees), neutral for ``neutral_s`` seconds,
    then talking, blinking and raising the brows. The face spans ``face_width`` of the image width.

    Returns per frame the detection, the true camera and the true expression weights (E,).
    """
    rng = np.random.default_rng(seed)
    f = focal_from_fov(width, hfov_deg)
    depth = f * 0.16 / (face_width * width)  # model origin distance for a ~16 cm wide face
    E = lm.expression_names
    dets, cams, weights = [], [], []
    for k in range(n):
        w = np.zeros(len(E))
        s = k / fps - neutral_s
        if s >= 0:
            w[E.index("jawOpen")] = 0.4 * (0.5 - 0.5 * np.cos(2 * np.pi * s / 0.7))
            w[E.index("mouthSmile_L")] = w[E.index("mouthSmile_R")] = 0.3 * (0.5 - 0.5 * np.cos(np.pi * s / 1.5))
            w[E.index("eyeBlink_L")] = w[E.index("eyeBlink_R")] = 0.8 if k % 30 < 3 else 0.0
            w[E.index("browInnerUp_L")] = w[E.index("browInnerUp_R")] = 0.5 * (0.5 - 0.5 * np.cos(np.pi * s / 3))
        cam = head_camera(20 * np.sin(k / 25), 8 * np.sin(k / 17), 5 * np.sin(k / 31),
                          (0.02 * np.sin(k / 40), 0.01, depth), f, width, height)
        dets.append(render_detection(lm, cam, w, identity, width, height, noise_px, rng))
        cams.append(cam)
        weights.append(w)
    return dets, cams, weights
