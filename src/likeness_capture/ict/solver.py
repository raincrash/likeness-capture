"""Small dense solvers for the per-frame face fit, ported from likeness's ``src/solver.ts``.

Point sets are (N, 3) arrays here; the TS packs them flat (xyz per point). Rotations are row-major
3x3 matrices acting on column vectors (``R @ p``), as in the TS.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Similarity:
    """dst ~= s * R @ src + t."""

    s: float = 1.0
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply(self, src: np.ndarray) -> np.ndarray:
        """(N, 3) -> (N, 3)."""
        return self.s * src @ self.R.T + self.t


def quat_to_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Row-major rotation matrix of a (not necessarily unit) quaternion."""
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def similarity(src: np.ndarray, dst: np.ndarray, w: np.ndarray, use: np.ndarray) -> Similarity:
    """Weighted similarity transform mapping src -> dst (Horn's quaternion method, always a proper rotation).

    src, dst: (N, 3); w: (N,) per-point weights; use: indices of the points that count.
    """
    S0, D0, W = src[use], dst[use], w[use]
    ms = W @ S0 / W.sum()
    md = W @ D0 / W.sum()
    sc, dc = S0 - ms, D0 - md
    S = (W[:, None] * sc).T @ dc  # (3, 3), S[r, c] = sum_i w_i sc_ir dc_ic
    var_s = float(W @ (sc * sc).sum(1))
    (Sxx, Sxy, Sxz), (Syx, Syy, Syz), (Szx, Szy, Szz) = S
    N = np.array([
        [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
        [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
        [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
        [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz],
    ])
    values, V = np.linalg.eigh(N)
    q = V[:, int(np.argmax(values))]  # (w, x, y, z) of the best rotation
    R = quat_to_mat(*q)
    s = float(W @ ((sc @ R.T) * dc).sum(1)) / var_s
    return Similarity(s, R, md - s * R @ ms)


def cholesky_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solves the SPD system A x = b. Like the TS, near-zero pivots are clamped instead of failing."""
    n = len(b)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            L[i, j] = np.sqrt(max(s, 1e-18)) if i == j else s / L[j, j]
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - L[i + 1 :, i] @ x[i + 1 :]) / L[i, i]
    return x


@dataclass
class FitOptions:
    """Options of :class:`LinearFitter` (``FitOptions`` in solver.ts)."""

    regularization: float = 0.02  # ridge weight on coefficients, relative to the data term's scale
    temporal: float = 0.05  # pull towards the prior coefficients passed to fit()
    min: float = -3.0  # box constraints on the coefficients
    max: float = 3.0
    iterations: int = 2


@dataclass
class FitResult:
    coeffs: np.ndarray  # (k,)
    rotation: np.ndarray  # (3, 3) model frame -> observation frame
    rmse: float


class LinearFitter:
    """Fits linear blendshape coefficients e so that base + B e matches observed landmarks up to an unknown
    similarity. The rigid alignment uses only ``rigid`` (stable upper-face points), so expressions don't
    leak into head pose.

    basis: (k, L, 3); weights: (L,) per-landmark weights; rigid: indices of the rigid landmarks.
    """

    def __init__(self, basis: np.ndarray, weights: np.ndarray, rigid: np.ndarray):
        self.B = basis.reshape(basis.shape[0], -1)  # (k, 3L)
        self.k = basis.shape[0]
        self.weights = weights
        self.rigid = rigid
        w3 = np.repeat(weights, 3)  # (3L,)
        self.BtWB = (self.B * w3) @ self.B.T  # (k, k)
        self.scale = float(np.trace(self.BtWB)) / self.k

    def fit(self, base: np.ndarray, observed: np.ndarray, prev: np.ndarray, opt: FitOptions) -> FitResult:
        """base, observed: (L, 3); prev: (k,) prior coefficients (also the starting point)."""
        k = self.k
        e = np.asarray(prev, float).copy()
        w3 = np.repeat(self.weights, 3)
        lam = opt.regularization * self.scale
        mu = opt.temporal * self.scale
        A = self.BtWB + (lam + mu) * np.eye(k)
        base_f = base.reshape(-1)
        sim = Similarity()
        aligned = observed
        for _ in range(opt.iterations):
            model = (base_f + e @ self.B).reshape(-1, 3)
            sim = similarity(observed, model, self.weights, self.rigid)
            aligned = sim.apply(observed)
            rhs = (self.B * w3) @ (aligned.reshape(-1) - base_f) + mu * np.asarray(prev, float)
            e = np.clip(cholesky_solve(A, rhs), opt.min, opt.max)
        resid = (base_f + e @ self.B).reshape(-1, 3) - aligned
        rmse = float(np.sqrt((self.weights * (resid * resid).sum(1)).sum() / self.weights.sum()))
        return FitResult(e, sim.R.T, rmse)


class BoundedRidge:
    """Box-constrained ridge regression with a prior:

        min ||W^(1/2) (B^T w - y)||^2 + sum_a D_a (lam_a w_a^2 + mu (w_a - prior_a)^2),   lo <= w <= hi

    with D_a = (B W B^T)_aa (Jacobi scaling, so lam and mu mean the same for small and large shapes).
    Bounds are enforced by fixing violated coefficients at the bound and re-solving the rest (a few
    active-set passes). B: (k, n) rows of shapes; W: (n,).
    """

    def __init__(self, B: np.ndarray, W: np.ndarray):
        self.B = B
        self.W = W
        self.k = B.shape[0]
        self.BtWB = (B * W) @ B.T  # (k, k)
        self.scale = float(np.trace(self.BtWB)) / self.k or 1.0

    def solve(
        self, y: np.ndarray, prior: np.ndarray, lam_rel: float, mu_rel: float,
        lo: float = 0.0, hi: float = 1.0, lam_scale: np.ndarray | None = None,
    ) -> np.ndarray:
        k = self.k
        D = np.maximum(np.diag(self.BtWB), 1e-3 * self.scale)
        Bty = (self.B * self.W) @ y + mu_rel * D * prior
        lam = lam_rel * (lam_scale if lam_scale is not None else np.ones(k))
        w = np.zeros(k)
        fixed = np.zeros(k, dtype=np.int8)  # 0 free, -1 at lo, +1 at hi
        for _ in range(4):
            free, held = np.flatnonzero(fixed == 0), np.flatnonzero(fixed)
            rhs = Bty[free] - self.BtWB[np.ix_(free, held)] @ np.where(fixed[held] > 0, hi, lo)
            A = self.BtWB[np.ix_(free, free)] + np.diag(D[free] * (lam[free] + mu_rel))
            x = cholesky_solve(A, rhs) if len(free) else np.zeros(0)
            changed = False
            for i, a in enumerate(free):
                if x[i] < lo:
                    fixed[a], changed = -1, True
                elif x[i] > hi:
                    fixed[a], changed = 1, True
                w[a] = min(hi, max(lo, x[i]))
            w[fixed > 0], w[fixed < 0] = hi, lo
            if not changed:
                break
        return w


class OneEuro:
    """One Euro filter (Casiez et al. 2012): low lag on fast motion, smooth when still. Filters n channels."""

    def __init__(self, min_cutoff: np.ndarray, beta: float = 1.5, d_cutoff: float = 1.0):
        self.min_cutoff = np.asarray(min_cutoff, float)
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = np.zeros_like(self.min_cutoff)
        self.dx = np.zeros_like(self.min_cutoff)
        self.t = -1.0

    def filter(self, value: np.ndarray, t_sec: float, min_cutoff: np.ndarray | None = None) -> np.ndarray:
        """Filtered copy of ``value`` at time ``t_sec``; ``min_cutoff`` overrides the stored cutoffs once."""
        cut = self.min_cutoff if min_cutoff is None else min_cutoff
        if self.t < 0 or t_sec <= self.t:
            self.x = np.asarray(value, float).copy()
            self.dx = np.zeros_like(self.x)
            self.t = t_sec
            return self.x.copy()
        dt = min(t_sec - self.t, 0.25)
        self.t = t_sec

        def alpha(cutoff):
            return 1 / (1 + 1 / (2 * np.pi * cutoff * dt))

        d = (value - self.x) / dt
        self.dx = self.dx + alpha(self.d_cutoff) * (d - self.dx)
        self.x = self.x + alpha(cut + self.beta * np.abs(self.dx)) * (value - self.x)
        return self.x.copy()
