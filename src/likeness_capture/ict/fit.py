"""Fits of the ICT landmark model to MediaPipe's 2D landmarks through a perspective camera.

- :func:`fit_expressions` and :func:`refine_frame`: ported from likeness-splat's ``src/expressionFit.ts``
  (mouth and jaw weights refit to the 2D landmarks; the per-frame camera refinement).
- :func:`refine_identity_2d` and :func:`estimate_hfov` (new here, no TS counterpart): one identity shared
  by all frames, fitted to the 2D landmarks through perspective cameras by alternating PnP
  (:func:`pnp.refine_pose`) and a Gauss-Newton identity step. The focal length search of the intrinsics
  stage runs it at each candidate focal length; the one with the lowest total reprojection cost wins.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .driver import JAW_LANDMARKS
from .mediapipe_face import LIP_LANDMARKS
from .model import LandmarkModel
from .pnp import Camera, camera_from_head, focal_from_fov, posed_landmarks, refine_pose
from .solver import Similarity

#: ICT shapes refined from the landmarks: jaw, lips, cheeks (expressionFit.ts MOUTH_SHAPES).
MOUTH_SHAPES = [
    "jawOpen", "jawForward", "jawLeft", "jawRight", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmile_L", "mouthSmile_R", "mouthFrown_L", "mouthFrown_R", "mouthDimple_L", "mouthDimple_R",
    "mouthStretch_L", "mouthStretch_R", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPress_L", "mouthPress_R", "mouthLowerDown_L", "mouthLowerDown_R", "mouthUpperUp_L", "mouthUpperUp_R",
]


def _projection_jacobian(cam: Camera, X: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """d(pixels)/d(coefficient) for model-space displacement fields.

    X: (N, 3) camera-space points; dirs: (k, N, 3) model-space deltas per coefficient.
    Returns Ju, Jv: (k, N), the u and v derivatives.
    """
    dX = dirs @ cam.R_wc.T  # (k, N, 3) camera-space deltas
    iz = 1 / X[:, 2]
    Ju = cam.fx * (dX[..., 0] * iz - X[:, 0] * dX[..., 2] * iz * iz)
    Jv = cam.fy * (dX[..., 1] * iz - X[:, 1] * dX[..., 2] * iz * iz)
    return Ju, Jv


def fit_expressions(
    cam: Camera,
    lm: LandmarkModel,
    names: list[str],
    weights: np.ndarray,
    observed: np.ndarray,
    identity: np.ndarray | None = None,
    shapes: list[str] = MOUTH_SHAPES,
    prior: float = 1500.0,
    iterations: int = 8,
) -> np.ndarray:
    """``weights`` (E, ``names`` order) with ``shapes`` refit so the landmark model, posed with ``identity``,
    projects through ``cam`` onto ``observed`` (L, 2 pixels, landmark-model order).

    Projected Gauss-Newton with box constraints [0, 1] and a prior towards the given weights (``prior``:
    squared pixels per unit weight), so shapes the landmarks barely see stay put.
    """
    shapes = [s for s in shapes if s in names and s in lm.expression_names]
    w = np.asarray(weights, float).copy()
    if not shapes:
        return w
    wi = np.array([names.index(s) for s in shapes])
    prior0 = w[wi].copy()
    bases = lm.expressions[[lm.expression_names.index(s) for s in shapes]]  # (m, L, 3)
    obs = np.asarray(observed, float)
    m = len(shapes)
    for _ in range(iterations):
        X = posed_landmarks(lm, names, w, identity) @ cam.R_wc.T + cam.t_wc  # (L, 3)
        ok = X[:, 2] > 1e-6
        Xo = X[ok]
        ru = cam.fx * Xo[:, 0] / Xo[:, 2] + cam.cx - obs[ok, 0]
        rv = cam.fy * Xo[:, 1] / Xo[:, 2] + cam.cy - obs[ok, 1]
        Ju, Jv = _projection_jacobian(cam, Xo, bases[:, ok])
        A = Ju @ Ju.T + Jv @ Jv.T + prior * np.eye(m)
        g = Ju @ ru + Jv @ rv + prior * (w[wi] - prior0)
        try:
            step = np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            break
        new = np.clip(w[wi] - step, 0, 1)
        moved = float(np.abs(new - w[wi]).max())
        w[wi] = new
        if moved < 1e-4:
            break
    return w


def observed_landmarks(lm: LandmarkModel, pixels: np.ndarray) -> np.ndarray:
    """MediaPipe's 2D landmarks (478, 2 pixels) in the landmark model's order: (L, 2)."""
    return np.asarray(pixels, float)[lm.mp_index]


def refine_frame(
    sim: Similarity,
    focal_px: float,
    lm: LandmarkModel,
    names: list[str],
    weights: np.ndarray,
    identity: np.ndarray | None,
    observed: np.ndarray,
    width: int,
    height: int,
    principal: tuple[float, float] | None = None,
    fit_mouth: bool = False,
    fy: float | None = None,
) -> tuple[Camera, np.ndarray]:
    """The full refinement for one tracked frame: camera from likeness's head pose, PnP, and optionally the
    mouth refit followed by PnP again. observed: (L, 2) pixels in landmark-model order. ``principal`` and
    ``fy`` override the image centre and fy = focal_px of likeness's camera.

    Like likeness-splat, the mouth refit is off by default: it improved the landmark fit but not the
    trained avatar.
    """
    cam = camera_from_head(sim, focal_px, width, height)
    if principal is not None:
        cam.cx, cam.cy = principal
    if fy is not None:
        cam.fy = fy
    cam = refine_pose(cam, posed_landmarks(lm, names, weights, identity), observed)
    if not fit_mouth:
        return cam, np.asarray(weights, float).copy()
    w = fit_expressions(cam, lm, names, weights, observed, identity)
    return refine_pose(cam, posed_landmarks(lm, names, w, identity), observed), w


# --- focal length search (intrinsics stage) -------------------------------------------------------------


def _initial_camera(points: np.ndarray, observed: np.ndarray, f: float, cx: float, cy: float) -> Camera | None:
    """EPnP starting pose (OpenCV), or None if it fails or puts the face behind the camera."""
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    ok, rvec, tvec = cv2.solvePnP(points, observed, K, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok or tvec[2, 0] <= 0:
        return None
    return Camera(cv2.Rodrigues(rvec)[0], tvec[:, 0].copy(), f, f, cx, cy)


def fit_identity_2d(
    cams: list[Camera],
    lm: LandmarkModel,
    weights: list[np.ndarray],
    observed: list[np.ndarray],
    identity: np.ndarray,
    use: np.ndarray,
    regularization: float,
    iterations: int = 2,
) -> np.ndarray:
    """Identity coefficients shared by all frames, cameras fixed: Gauss-Newton on

        sum_frames ||project(cam, posed(weights, identity)[use]) - observed[use]||^2 + regularization * |identity|^2

    weights: per frame (E,) in model order; observed: per frame (L, 2) pixels; use: landmark indices.
    """
    ident = np.asarray(identity, float).copy()
    nI = lm.n_identity
    basis = lm.identities[:, use]  # (I, U, 3)
    for _ in range(iterations):
        A = regularization * np.eye(nI)
        g = regularization * ident
        for cam, w, obs in zip(cams, weights, observed):
            X = lm.posed(w, ident)[use] @ cam.R_wc.T + cam.t_wc
            ru = cam.fx * X[:, 0] / X[:, 2] + cam.cx - obs[use, 0]
            rv = cam.fy * X[:, 1] / X[:, 2] + cam.cy - obs[use, 1]
            Ju, Jv = _projection_jacobian(cam, X, basis)
            A += Ju @ Ju.T + Jv @ Jv.T
            g += Ju @ ru + Jv @ rv
        ident -= np.linalg.solve(A, g)
    return ident


def refine_identity_2d(
    cams: list[Camera],
    lm: LandmarkModel,
    weights: list[np.ndarray],
    observed: list[np.ndarray],
    identity: np.ndarray,
    use: np.ndarray,
    regularization: float = 10.0,
    rounds: int = 6,
) -> tuple[np.ndarray, list[Camera]]:
    """Alternates :func:`fit_identity_2d` and per-frame PnP ``rounds`` times: (identity, refined cameras)."""
    ident = np.asarray(identity, float).copy()
    for _ in range(rounds):
        ident = fit_identity_2d(cams, lm, weights, observed, ident, use, regularization)
        cams = [refine_pose(c, lm.posed(w, ident)[use], o[use]) for c, w, o in zip(cams, weights, observed)]
    return ident, cams


def shape_landmarks(lm: LandmarkModel) -> np.ndarray:
    """Indices of the landmarks that 2D shape fits use: all but the lips and chin, which move with the
    mouth and jaw expressions, the least reliable part of the expression estimate."""
    mouth = set(LIP_LANDMARKS) | set(JAW_LANDMARKS)
    return np.array([l for l, mp in enumerate(lm.mp_index) if int(mp) not in mouth])


@dataclass
class FocalFit:
    hfov_deg: float
    fx: float
    rms_px: float  # RMS reprojection error at the best focal length
    identity: np.ndarray  # (I,) identity fitted jointly
    n_frames: int
    curve: list[tuple[float, float]]  # (hfov, rms px) of every evaluated candidate, sorted by hfov


def _cost_at(
    f: float, lm: LandmarkModel, weights: list[np.ndarray], observed: list[np.ndarray],
    cx: float, cy: float, use: np.ndarray, regularization: float, rounds: int,
) -> tuple[float, float, np.ndarray]:
    """(objective, RMS px, identity) of the joint pose + identity fit at focal length f."""
    ident = np.zeros(lm.n_identity)
    cams: list[Camera] = []
    keep_w, keep_o = [], []
    for w, obs in zip(weights, observed):
        cam = _initial_camera(lm.posed(w)[use], obs[use], f, cx, cy)
        if cam is not None:
            cams.append(refine_pose(cam, lm.posed(w)[use], obs[use]))
            keep_w.append(w)
            keep_o.append(obs)
    if not cams:
        return np.inf, np.inf, ident
    ident, cams = refine_identity_2d(cams, lm, keep_w, keep_o, ident, use, regularization, rounds)
    sq = sum(float(((c.project(lm.posed(w, ident)[use]) - o[use]) ** 2).sum()) for c, w, o in zip(cams, keep_w, keep_o))
    # Frames that failed to initialise count at a large fixed residual, so a candidate can't win by dropping them.
    sq += (len(weights) - len(cams)) * len(use) * 100.0**2
    return sq + regularization * float(ident @ ident), float(np.sqrt(sq / (len(weights) * len(use)))), ident


def estimate_hfov(
    lm: LandmarkModel,
    observed: list[np.ndarray],
    weights: list[np.ndarray],
    width: int,
    height: int,
    use: np.ndarray | None = None,
    # Geometric grid: long-lens footage (research datasets, cropped video) can be well under 20 degrees.
    coarse: np.ndarray = np.geomspace(8.0, 100.0, 16),
    tolerance_deg: float = 0.25,
    regularization: float = 10.0,
    rounds: int = 6,
) -> FocalFit:
    """Horizontal field of view minimising the total PnP reprojection error of the face over frames.

    observed: per frame (L, 2) pixels in landmark-model order; weights: per frame (E,) expression weights in
    model order (e.g. MediaPipe's scores mapped to ICT); use: landmark indices to fit (default
    :func:`shape_landmarks`).
    ``regularization`` is the N(0, 1) identity prior in squared pixels. Coarse grid over ``coarse``, then
    golden-section search around the best grid point. The principal point is the image centre.
    """
    cx, cy = width / 2, height / 2
    use = shape_landmarks(lm) if use is None else np.asarray(use)
    cache: dict[float, tuple[float, float, np.ndarray]] = {}

    def cost(h: float) -> float:
        h = round(float(h), 4)
        if h not in cache:
            cache[h] = _cost_at(focal_from_fov(width, h), lm, weights, observed, cx, cy, use, regularization, rounds)
        return cache[h][0]

    grid = [float(h) for h in coarse]
    best = min(grid, key=cost)
    i = grid.index(best)
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    while hi - lo > tolerance_deg:
        if cost(a) < cost(b):
            hi, b = b, a
            a = hi - g * (hi - lo)
        else:
            lo, a = a, b
            b = lo + g * (hi - lo)
    h = min(cache, key=lambda k: cache[k][0])
    _, rms, ident = cache[h]
    curve = sorted((k, v[1]) for k, v in cache.items())
    return FocalFit(h, focal_from_fov(width, h), rms, ident, len(observed), curve)
