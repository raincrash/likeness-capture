"""Perspective pose refinement (PnP), ported from likeness-splat's ``src/pnp.ts``, plus the camera that
likeness's head pose implies (``headPose`` in likeness's ``src/frameBuilder.ts`` and ``cameraFromHead`` in
likeness-splat's ``src/captureVideo.ts``).

likeness's head pose comes from a similarity fit that also uses MediaPipe's landmark depths, which are
only relative, so the face's distance can be off by 10-25 %. Each camera is refined against MediaPipe's
2D landmarks with the landmark model posed by the frame's expression weights: Gauss-Newton
(Levenberg-damped) over rotation and translation, intrinsics fixed.

Cameras are pinhole, OpenCV axes (x right, y down, z forward), and map ICT model space (metres, y up,
face towards +z) to camera space: x_cam = R_wc @ x_model + t_wc.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .model import LandmarkModel
from .solver import Similarity


@dataclass
class Camera:
    R_wc: np.ndarray  # (3, 3) model -> camera rotation
    t_wc: np.ndarray  # (3,) metres
    fx: float
    fy: float
    cx: float
    cy: float

    def project(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) model-space points -> (N, 2) pixels."""
        X = points @ self.R_wc.T + self.t_wc
        return np.stack([self.fx * X[:, 0] / X[:, 2] + self.cx, self.fy * X[:, 1] / X[:, 2] + self.cy], axis=1)


def focal_from_fov(width: float, hfov_deg: float = 65.0) -> float:
    """Focal length in pixels of a pinhole camera ``width`` pixels wide with this horizontal FOV."""
    return width / 2 / np.tan(np.radians(hfov_deg) / 2)


def posed_landmarks(
    lm: LandmarkModel, names: list[str], weights: np.ndarray, identity: np.ndarray | None = None
) -> np.ndarray:
    """Landmark positions (L, 3), model space, for expression weights given in ``names`` order."""
    w = np.zeros(lm.n_expressions)
    for e, name in enumerate(lm.expression_names):
        if name in names:
            w[e] = weights[names.index(name)]
    return lm.posed(w, identity)


def reprojection_error(cam: Camera, points: np.ndarray, observed: np.ndarray) -> float:
    """Mean reprojection error (pixels) of ``points`` (N, 3) against ``observed`` (N, 2)."""
    return float(np.linalg.norm(cam.project(points) - observed, axis=1).mean())


def camera_from_head(sim: Similarity, focal_px: float, width: int, height: int) -> Camera:
    """The camera implied by likeness's head similarity (``FaceDriver.last_sim``: centred camera pixels, x right,
    y up, z towards the camera -> model metres), principal point at the image centre.

    headPose: the head rotation is R^T (model -> camera); the model origin's metric offset is -R^T t and its
    depth focal * s (s is metres per pixel at the face). cameraFromHead then flips y and z to OpenCV axes.
    (The TS goes through a quaternion in between; that round trip is the identity for a proper rotation.)
    """
    Rh = sim.R.T
    p = -Rh @ sim.t
    flip = np.diag([1.0, -1.0, -1.0])
    return Camera(flip @ Rh, np.array([p[0], -p[1], focal_px * sim.s]), focal_px, focal_px, width / 2, height / 2)


def _rotate(w: np.ndarray, R: np.ndarray) -> np.ndarray:
    """exp([w]) @ R for a rotation vector w (Rodrigues)."""
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return R.copy()
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ R


def _solve(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Dense solve; None if singular (the TS's partial-pivoting elimination)."""
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None


def refine_pose(cam: Camera, points: np.ndarray, observed: np.ndarray, iterations: int = 15) -> Camera:
    """Refines ``cam``'s rotation and translation so ``points`` (N, 3, model space) project onto ``observed``
    (N, 2, pixels). Returns a new camera; intrinsics are kept."""
    fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
    P = np.asarray(points, float)
    obs = np.asarray(observed, float)

    def evaluate(R, t, normal: bool):
        """Squared reprojection cost at (R, t); with ``normal``, also H = J^T J (6, 6) and g = J^T r (6,)."""
        q = P @ R.T  # (N, 3) rotated points
        X = q + t
        Z = X[:, 2]
        if np.any(Z <= 1e-6):
            return np.inf, None, None
        iz = 1 / Z
        ru = fx * X[:, 0] * iz + cx - obs[:, 0]
        rv = fy * X[:, 1] * iz + cy - obs[:, 1]
        cost = float(ru @ ru + rv @ rv)
        if not normal:
            return cost, None, None
        # du/dX = (fx/Z, 0, -fx X/Z^2), dv/dX = (0, fy/Z, -fy Y/Z^2). Left perturbation exp([w]) R p:
        # dX/dw = -[q]x, dX/dt = I.
        a0, a2 = fx * iz, -fx * X[:, 0] * iz * iz
        b1, b2 = fy * iz, -fy * X[:, 1] * iz * iz
        qx, qy, qz = q[:, 0], q[:, 1], q[:, 2]
        zero = np.zeros_like(Z)
        Ju = np.stack([a2 * qy, a0 * qz - a2 * qx, -a0 * qy, a0, zero, a2], axis=1)  # (N, 6)
        Jv = np.stack([-b1 * qz + b2 * qy, -b2 * qx, b1 * qx, zero, b1, b2], axis=1)
        H = Ju.T @ Ju + Jv.T @ Jv
        g = Ju.T @ ru + Jv.T @ rv
        return cost, H, g

    R, t = np.asarray(cam.R_wc, float).copy(), np.asarray(cam.t_wc, float).copy()
    cost, H, g = evaluate(R, t, True)
    lam = 1e-3
    for _ in range(iterations):
        if not np.isfinite(cost):
            break
        A = H.copy()
        A[np.diag_indices(6)] *= 1 + lam
        step = _solve(A, -g)
        if step is None:
            break
        Rn, tn = _rotate(step[:3], R), t + step[3:]
        c, _, _ = evaluate(Rn, tn, False)
        if c < cost:
            R, t, lam = Rn, tn, max(lam / 3, 1e-9)
            done = cost - c < 1e-10 * cost
            cost, H, g = evaluate(R, t, True)
            if done:
                break
        else:
            lam *= 10
    return replace(cam, R_wc=R, t_wc=t)
