"""The per-frame face track: MediaPipe detections -> ICT identity, expression weights and PnP cameras.

This is likeness-splat's capture loop (``src/captureVideo.ts`` + ``refineFrame`` in ``expressionFit.ts``)
driving likeness's FaceDriver (``src/driver.ts``) with the capture settings (FAITHFUL_DRIVE, smoothing 0.1),
rewritten for offline video:

1. Calibrate the neutral face on the face frames of the first ``calibration_s`` seconds, then fit the
   identity to it (likeness-splat calls ``fitIdentity()`` once, right after calibration).
2. Drive every frame from the start with the calibrated driver: its weights and head similarity give the
   initial camera, which PnP refines against MediaPipe's 2D landmarks.
3. Optionally (``refine_identity``, on by default; not in likeness) refit the identity to the 2D landmarks
   of up to 60 training frames (held-out ones excluded) spread over the clip through their perspective
   cameras, then repeat step 2.
   likeness fits identity to MediaPipe's pseudo-3D landmarks with a similarity, which cannot absorb
   perspective: on a face filling a third of a webcam image the shape stays several millimetres off and
   the PnP rotations inherit a ~3 degree bias. The 2D refit removes most of it.

Offline, step 2 can revisit the calibration frames, so unlike the live capture (which drops them) every
frame gets calibrated weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .driver import CAPTURE_DRIVE, DriveOptions, FaceDriver
from .fit import observed_landmarks, refine_frame, refine_identity_2d, shape_landmarks
from .mediapipe_face import N_LANDMARKS, FaceDetection
from .model import LandmarkModel
from .pnp import Camera, posed_landmarks, reprojection_error
from .solver import OneEuro

#: Frames used by the 2D identity refit.
IDENTITY_FRAMES = 60


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def _drive(
    driver: FaceDriver, detections: Sequence[FaceDetection | None], times_s: Sequence[float],
    width: int, height: int, intr: Intrinsics, options: DriveOptions,
) -> list[tuple[Camera, np.ndarray] | None]:
    """Steps the calibrated driver through all frames (fresh temporal filter): per frame (PnP camera,
    expression weights in model order), or None without a face or with a degenerate alignment."""
    lm = driver.lm
    f = driver.filter
    driver.filter = OneEuro(f.min_cutoff, f.beta, f.d_cutoff)
    out: list[tuple[Camera, np.ndarray] | None] = []
    for det, t in zip(detections, times_s):
        if det is None:
            out.append(None)
            continue
        driver.update(det.points(width, height), det.blendshapes, options, t)
        sim = driver.last_sim
        if sim is None or not (np.isfinite(sim.s) and sim.s > 0):
            out.append(None)
            continue
        observed = observed_landmarks(lm, det.pixels(width, height))
        out.append(refine_frame(
            sim, intr.fx, lm, lm.expression_names, driver.weights, driver.identity, observed, width, height,
            principal=(intr.cx, intr.cy), fy=intr.fy,
        ))
    return out


def track_faces(
    lm: LandmarkModel,
    detections: Sequence[FaceDetection | None],
    times_s: Sequence[float],
    indices: Sequence[int],
    width: int,
    height: int,
    intr: Intrinsics,
    calibration_s: float = 1.5,
    options: DriveOptions = CAPTURE_DRIVE,
    refine_identity: bool = True,
    max_error: float = 0.04,
    holdout: Sequence[bool] | None = None,
) -> dict:
    """track.json (see core.artifacts) for a sequence of detections (None = no face in that frame).

    times_s: frame times (seconds, increasing); indices: frame indices written to track.json.
    A frame is ``ok`` when a face was found, the pose is finite and in front of the camera, and the mean
    reprojection error is below ``max_error`` times the face's size in the image (bounding-box side).
    Frames that are not ok carry placeholders: identity rotation, zero translation and weights, and the
    landmarks MediaPipe found (zeros if none). Frames with a pose also get ``reproj_px``.
    holdout: per frame, True for held-out evaluation frames; they are tracked but not used by the identity refit.
    """
    names = lm.expression_names
    faces = [i for i, d in enumerate(detections) if d is not None]
    if not faces:
        raise ValueError("no face was found in any frame")
    t0 = times_s[faces[0]]
    calib = [i for i in faces if times_s[i] - t0 < calibration_s] or faces[:1]

    # 1. Neutral calibration and identity (likeness).
    driver = FaceDriver(lm)
    driver.calibrate(len(calib))
    for i in calib:
        driver.update(detections[i].points(width, height), detections[i].blendshapes, options, times_s[i])
    driver.fit_identity()

    # 2. Every frame, calibrated.
    poses = _drive(driver, detections, times_s, width, height, intr, options)

    # 3. Identity refit to the 2D landmarks through the perspective cameras, then every frame again.
    if refine_identity:
        posed = [i for i, p in enumerate(poses) if p is not None and not (holdout and holdout[i])]
        pick = [posed[int(round(k))] for k in np.linspace(0, len(posed) - 1, min(IDENTITY_FRAMES, len(posed)))]
        observed = [observed_landmarks(lm, detections[i].pixels(width, height)) for i in pick]
        identity, _ = refine_identity_2d(
            [poses[i][0] for i in pick], lm, [poses[i][1] for i in pick], observed, driver.identity, shape_landmarks(lm)
        )
        driver.set_identity(identity)
        poses = _drive(driver, detections, times_s, width, height, intr, options)

    frames = []
    for i, (det, pose) in enumerate(zip(detections, poses)):
        rec = {"index": int(indices[i]), "ok": False, "R_wc": np.eye(3).reshape(-1).tolist(), "t_wc": [0.0, 0.0, 0.0],
               "weights": [0.0] * len(names), "landmarks2d": np.zeros((N_LANDMARKS, 2)).tolist()}
        frames.append(rec)
        if det is None:
            continue
        px = det.pixels(width, height)  # (478, 2)
        rec["landmarks2d"] = np.round(px, 2).tolist()
        if pose is None:
            continue
        cam, weights = pose
        P = posed_landmarks(lm, names, weights, driver.identity)
        if not (np.all(np.isfinite(cam.R_wc)) and np.all(np.isfinite(cam.t_wc)) and np.all(P @ cam.R_wc[2] + cam.t_wc[2] > 0)):
            continue
        observed = observed_landmarks(lm, px)
        err = reprojection_error(cam, P, observed)
        size = float((observed.max(0) - observed.min(0)).max())
        rec.update(
            ok=bool(err < max_error * size),
            R_wc=cam.R_wc.reshape(-1).tolist(),
            t_wc=cam.t_wc.tolist(),
            weights=np.round(weights, 5).tolist(),
            reproj_px=round(err, 3),
        )
    return {"identity": driver.identity.tolist(), "expression_names": list(names), "frames": frames}
