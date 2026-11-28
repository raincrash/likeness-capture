"""MediaPipe results -> ICT expression weights + head pose, ported from likeness's ``src/driver.ts`` (FaceDriver).

1. MediaPipe's ARKit scores map 1:1 onto ICT's expressions, with the user's neutral baseline removed and
   a per-channel gain (ICT splits browInnerUp and cheekPuff into halves: both are driven by the one score).
2. With ``refine``, a full-face landmark fit (LinearFitter) solves all expression weights on top of the
   scores, which act as a prior.
3. Head pose: a similarity aligning the observed 3D landmarks to the posed model on rigid upper-face points.
4. Lip-sync: mouth/jaw weights are re-solved from how far the lip and chin landmarks moved from the
   calibrated neutral face (in the model frame), with the scores as a prior.
5. A One Euro filter smooths still faces without lagging fast lip motion.

Not ported: the microphone speech assist and the lip-gap diagnostic (browser-only).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

from .mediapipe_face import FACE_OVAL_LANDMARKS, LIP_LANDMARKS, MEDIAPIPE_BLENDSHAPES, RIGID_LANDMARKS
from .model import LandmarkModel
from .solver import BoundedRidge, FitOptions, LinearFitter, OneEuro, Similarity, similarity

#: Chin and lower-face points that move with the jaw, besides the lips.
JAW_LANDMARKS = [152, 148, 176, 149, 150, 377, 400, 378, 379, 175, 199, 200, 18, 83, 313, 182, 406, 57, 287, 212, 432, 202, 422]
#: Face frames averaged for the neutral calibration (likeness: ~1.5 s at 30 fps).
CALIBRATION_FRAMES = 45


@dataclass
class DriveOptions(FitOptions):
    """``DriveOptions`` of driver.ts, with likeness's defaults (``defaultDriveOptions``)."""

    min: float = 0.0
    max: float = 1.0
    temporal: float = 0.3
    regularization: float = 0.01
    refine: bool = False  # full-face landmark refinement of all expression weights
    lip_sync: bool = True  # fit mouth/jaw shapes to lip landmark motion relative to the calibrated neutral
    gain: float = 1.2  # multiplier on MediaPipe scores (after removing the neutral baseline)
    mouth_gain: float = 2.0  # extra multiplier for mouth and jaw scores
    lip_gain: float = 1.8  # multiplier on measured lip motion before fitting
    lip_prior: float = 0.15  # how strongly the lip fit sticks to MediaPipe's scores
    smoothing: float = 0.35  # 0 = raw, 0.9 = very smooth


#: likeness-splat's settings for photoreal avatars (likeness-splat/src/tracking.ts): no exaggeration, full refit.
FAITHFUL_DRIVE = DriveOptions(gain=1.0, mouth_gain=1.0, lip_gain=1.0, refine=True)
#: What likeness-splat's capture runs with: FAITHFUL_DRIVE and little smoothing, so weights don't lag the images.
CAPTURE_DRIVE = replace(FAITHFUL_DRIVE, smoothing=0.1)


def mediapipe_name(ict_name: str) -> str:
    """ICT name ("browDown_L") -> MediaPipe blendshape name ("browDownLeft")."""
    return re.sub(r"_R$", "Right", re.sub(r"_L$", "Left", ict_name))


def blendshape_sources(ict_names: list[str], mediapipe_names: list[str] = MEDIAPIPE_BLENDSHAPES) -> list[str | None]:
    """For each ICT expression, the MediaPipe score that drives it (or None: PupilDilate, cheekRaiser)."""
    known = set(mediapipe_names)
    out = []
    for n in ict_names:
        cands = [mediapipe_name(n), re.sub(r"_[LR]$", "", n)]
        out.append(next((c for c in cands if c in known), None))
    return out


def source_scores(sources: list[str | None], blendshapes: dict[str, float]) -> np.ndarray:
    """(E,) the raw MediaPipe score driving each ICT expression (0 where it has none)."""
    return np.array([blendshapes.get(s, 0.0) if s else 0.0 for s in sources])


def _is_mouth_shape(name: str) -> bool:
    return re.match(r"^(jaw|mouth|cheekPuff)", name) is not None


class FaceDriver:
    """Turns MediaPipe frames into filtered ICT expression weights and a head similarity.

    Per frame, :meth:`update` takes ``points`` (478, 3) in likeness's TrackFrame convention (pixels from
    the image centre, x right, y up, z towards the camera; :meth:`FaceDetection.points`) and the blendshape
    scores. Afterwards ``weights`` (E,) holds the filtered ICT weights and ``last_sim`` the similarity
    mapping the observation into the model frame (metres).
    """

    def __init__(self, lm: LandmarkModel, mediapipe_names: list[str] = MEDIAPIPE_BLENDSHAPES):
        self.lm = lm
        nE = lm.n_expressions
        names = lm.expression_names
        mp = [int(i) for i in lm.mp_index]
        oval, lips, jaw = set(FACE_OVAL_LANDMARKS), set(LIP_LANDMARKS), set(JAW_LANDMARKS)
        self.lm_weights = np.array([0.3 if i in oval else 1.0 for i in mp])  # (L,)
        self.rigid = np.array([l for l, i in enumerate(mp) if i in RIGID_LANDMARKS])
        if len(self.rigid) < 4:
            raise ValueError("landmark embedding is missing the rigid upper-face points")
        self.mouth_lm = np.array([l for l, i in enumerate(mp) if i in lips or i in jaw])
        self.basis = lm.expressions  # (E, L, 3)
        self.fitter = LinearFitter(self.basis, self.lm_weights, self.rigid)
        self.sources = blendshape_sources(names, mediapipe_names)

        # Lip-sync subproblem: mouth expressions x mouth landmarks. cheekPuff is left to MediaPipe: in a
        # landmark fit it soaks up jaw motion.
        self.mouth_expr = np.array([e for e, n in enumerate(names) if re.match(r"^(jaw|mouth)", n) and self.sources[e]])
        B = self.basis[self.mouth_expr][:, self.mouth_lm].reshape(len(self.mouth_expr), -1)  # (M, 3 * Lm)
        w = np.array([1.0 if mp[l] in lips else 0.5 for l in self.mouth_lm])
        W = np.stack([w, w, 0.25 * w], axis=1).reshape(-1)  # MediaPipe's z is noisier than x/y: it counts less
        self.lip_solver = BoundedRidge(B, W)
        # Sideways/forward jaw and mouth shifts are rare in speech but can absorb fit error: damp them.
        damped = {"jawForward", "jawLeft", "jawRight", "mouthLeft", "mouthRight"}
        self.lip_lam_scale = np.array([40.0 if names[e] in damped else 1.0 for e in self.mouth_expr])

        min_cutoff = np.array([6.0 if _is_mouth_shape(n) else 1.2 for n in names])
        # Speech is 4-6 syllables/s: the derivative estimate must keep up (d_cutoff 6 Hz).
        self.filter = OneEuro(min_cutoff, beta=3.0, d_cutoff=6.0)
        self.is_mouth = np.array([_is_mouth_shape(n) for n in names])

        self.weights = np.zeros(nE)
        self.identity = np.zeros(lm.n_identity)
        self.base_lm = lm.base()  # (L, 3) neutral + identity
        self.last_sim: Similarity | None = None
        self.rmse = 0.0
        self.baseline = np.zeros(nE)
        self.neutral_lm = np.zeros((lm.count, 3))
        self.raw_neutral: np.ndarray | None = None  # (L, 3) average raw observation of the neutral face
        self.calibration_frames = CALIBRATION_FRAMES
        self.calibrate()

    @property
    def calibrated(self) -> bool:
        return self._calib_n >= self.calibration_frames

    def calibrate(self, frames: int | None = None) -> None:
        """Starts a neutral-face calibration over the next ``frames`` face frames (default 45)."""
        if frames is not None:
            self.calibration_frames = frames
        self._calib_n = 0
        self._calib_scores = np.zeros(self.lm.n_expressions)
        self._calib_obs = np.zeros((self.lm.count, 3))

    def set_identity(self, coeffs: np.ndarray) -> None:
        """Applies identity coefficients to the landmark model and re-derives the calibrated neutral."""
        self.identity = np.zeros(self.lm.n_identity)
        k = min(len(coeffs), self.lm.n_identity)
        self.identity[:k] = coeffs[:k]
        self.base_lm = self.lm.base(self.identity)
        self._update_neutral()

    def _update_neutral(self) -> None:
        if self.raw_neutral is None:
            return
        sim = similarity(self.raw_neutral, self.base_lm, self.lm_weights, self.rigid)
        self.neutral_lm = sim.apply(self.raw_neutral)

    def fit_identity(self, regularization: float = 0.05) -> np.ndarray | None:
        """Fits identity coefficients (N(0, 1) PCA weights) to the calibrated neutral face and applies them.
        Returns them, or None until calibration has finished."""
        if self.raw_neutral is None:
            return None
        all_lm = np.arange(self.lm.count)
        fitter = LinearFitter(self.lm.identities, self.lm_weights, all_lm)
        opt = FitOptions(regularization=regularization, temporal=0.0, min=-3.0, max=3.0, iterations=4)
        fit = fitter.fit(self.lm.neutral, self.raw_neutral, np.zeros(self.lm.n_identity), opt)
        self.set_identity(fit.coeffs)
        return fit.coeffs

    def model_landmarks(self, w: np.ndarray) -> np.ndarray:
        """base_lm + sum_e w_e * expr_e: (L, 3)."""
        return self.base_lm + np.einsum("e,elc->lc", w, self.basis)

    def update(self, points: np.ndarray, blendshapes: dict[str, float], opt: DriveOptions, t_sec: float) -> None:
        """One face frame. points: (478, 3) TrackFrame points; blendshapes: MediaPipe name -> score."""
        raw = source_scores(self.sources, blendshapes)  # (E,)

        # 1. Scores -> prior weights, relative to the user's neutral.
        b = self.baseline
        s = np.maximum(0, raw - b) / np.maximum(0.05, 1 - b)
        g = opt.gain * np.where(self.is_mouth, opt.mouth_gain, 1.0)
        prior = np.minimum(1, s * g)

        # 2. Head pose: align observed landmarks to the model on rigid upper-face points.
        observed = np.asarray(points, float)[self.lm.mp_index]  # (L, 3)
        target = prior.copy()
        if opt.refine:
            target = self.fitter.fit(self.base_lm, observed, prior, opt).coeffs.copy()
        model_lm = self.model_landmarks(target)
        sim = similarity(observed, model_lm, self.lm_weights, self.rigid)
        aligned = sim.apply(observed)
        self.last_sim = sim
        d = ((aligned - model_lm) ** 2).sum(1)
        self.rmse = float(np.sqrt((self.lm_weights * d).sum() / self.lm_weights.sum()))

        # 3. Calibration: average scores and observed landmarks of a relaxed face.
        if not self.calibrated:
            self._calib_scores += raw
            self._calib_obs += observed
            self._calib_n += 1
            if self.calibrated:
                self.baseline = np.minimum(0.5, self._calib_scores / self._calib_n)
                self.raw_neutral = self._calib_obs / self._calib_n
                self._update_neutral()

        # 4. Lip-sync: solve mouth shapes from lip/chin motion relative to neutral.
        if opt.lip_sync and self.calibrated:
            non_mouth = target.copy()
            non_mouth[self.mouth_expr] = 0
            neutral_model = self.model_landmarks(non_mouth)
            m = self.mouth_lm
            # Measured motion from the user's neutral, scaled by lip_gain, minus what non-mouth shapes explain.
            y = opt.lip_gain * (aligned[m] - self.neutral_lm[m]) - (neutral_model[m] - self.base_lm[m])
            w = self.lip_solver.solve(y.reshape(-1), target[self.mouth_expr], 0.005, opt.lip_prior, 0, 1, self.lip_lam_scale)
            target[self.mouth_expr] = w

        # 5. Temporal filtering (smoothing 0.35 -> ~1x the base cutoffs).
        scale = 1 / (0.15 + 2.4 * opt.smoothing)
        self.weights = self.filter.filter(target, t_sec, self.filter.min_cutoff * scale)
