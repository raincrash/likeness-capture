"""intrinsics: the pinhole camera of the clip -> ``intrinsics/intrinsics.json``.

``cfg["intrinsics"]``:

- ``"fixed"`` (or any run with ``cfg["hfov"]`` set): fx from that horizontal field of view.
- ``"face"``, and ``"auto"`` in avatar mode: the focal length is estimated by fitting the ICT face to
  MediaPipe's landmarks on ~60 training frames spread across the clip, searching the field of view that minimises
  the total PnP reprojection error (identity fitted jointly; see ``ict.fit.estimate_hfov``). If too few
  frames show a face, it falls back to likeness's 65 degree webcam default (``method: "default"``).
- ``"auto"`` in scene mode: a 60 degree default (``method: "default"``), which the cameras stage may refine.

Square pixels (fy = fx) and the principal point at the image centre throughout.
"""

from __future__ import annotations

import numpy as np

from .. import models
from ..core.artifacts import frames_index, read_rgb, write_json
from ..core.pipeline import Context, stage
from ..core.weights import resolve
from ..ict import mediapipe_face
from ..ict.driver import blendshape_sources, source_scores
from ..ict.fit import estimate_hfov, observed_landmarks
from ..ict.model import load_landmark_model
from ..ict.pnp import focal_from_fov

SCENE_DEFAULT_HFOV = 60.0
#: likeness's DEFAULT_HFOV_DEG, assumed for an uncalibrated webcam.
FACE_DEFAULT_HFOV = 65.0
#: Frames sampled for the face-based estimate, and the fewest with a face it accepts.
FACE_FRAMES = 60
MIN_FACE_FRAMES = 5


def intrinsics_record(width: int, height: int, hfov_deg: float, method: str, **extra) -> dict:
    """intrinsics.json for a centred pinhole camera with square pixels."""
    f = float(focal_from_fov(width, hfov_deg))
    return {"fx": f, "fy": f, "cx": width / 2, "cy": height / 2, "width": width, "height": height,
            "hfov_deg": float(hfov_deg), "method": method, **extra}


def estimate_from_detections(
    detections: list[mediapipe_face.FaceDetection | None], width: int, height: int
) -> dict | None:
    """intrinsics.json from MediaPipe detections (None = no face), or None if too few frames show a face.

    Expression weights come straight from MediaPipe's scores.
    """
    faces = [d for d in detections if d is not None]
    if len(faces) < MIN_FACE_FRAMES:
        return None
    lm = load_landmark_model()
    sources = blendshape_sources(lm.expression_names)
    observed = [observed_landmarks(lm, d.pixels(width, height)) for d in faces]
    weights = [source_scores(sources, d.blendshapes) for d in faces]
    fit = estimate_hfov(lm, observed, weights, width, height)
    rise = fov_sharpness(fit.curve, fit.hfov_deg, fit.rms_px)
    return intrinsics_record(width, height, fit.hfov_deg, "face", rms_px=round(fit.rms_px, 3), frames_used=fit.n_frames,
                             rms_rise=round(rise, 4), confident=bool(rise >= MIN_RMS_RISE))


def fov_sharpness(curve: list[tuple[float, float]], best_hfov: float, best_rms: float, ratio: float = 1.5) -> float:
    """How well the data pins down the FOV: the relative RMS increase at best/ratio and best*ratio (the smaller).

    Perspective cues fade with focal length, so for long-lens footage the cost is nearly flat and the size/depth
    ambiguity of a single camera lets the face shape absorb a wrong focal length. Below MIN_RMS_RISE the
    estimate should not be trusted (on INSTA's ~12 degree footage the curve rises ~1% between 15 and 40 degrees).
    """
    def rms_near(h: float) -> float:
        return min(curve, key=lambda c: abs(np.log(c[0] / h)))[1]

    return min(rms_near(best_hfov / ratio), rms_near(best_hfov * ratio)) / best_rms - 1.0


def _detect_spread(ctx: Context, frames: list[dict], n: int) -> list[mediapipe_face.FaceDetection | None]:
    """MediaPipe on ``n`` training frames (held-out ones excluded) spread evenly across the clip, in order."""
    task = resolve("mediapipe-face-landmarker", "face_landmarker.task")
    allow = ctx.cfg.get("allow_noncommercial", False)
    ctx.licenses.use(models.FACE_LANDMARKER, allow_noncommercial=allow)
    ctx.licenses.use(models.ICT_FACEKIT, allow_noncommercial=allow)
    frames = [f for f in frames if not f.get("holdout")]
    pick = sorted({int(round(i)) for i in np.linspace(0, len(frames) - 1, min(n, len(frames)))})
    folder = ctx.work / "ingest" / "frames"
    images = (read_rgb(folder / frames[i]["file"]) for i in pick)
    return list(mediapipe_face.detect_frames(task, images, [frames[i]["time"] * 1000 for i in pick]))


MIN_RMS_RISE = 0.03  # see fov_sharpness


@stage("intrinsics", config=("intrinsics", "hfov", "mode"), depends=("ingest",))
def run(ctx: Context) -> dict:
    cfg = ctx.cfg
    index = frames_index(ctx.work)
    W, H = int(index["width"]), int(index["height"])
    method = cfg.get("intrinsics", "auto")
    if cfg.get("hfov") is not None:
        rec = intrinsics_record(W, H, float(cfg["hfov"]), "fixed")
    elif method == "fixed":
        raise ValueError('intrinsics="fixed" needs a field of view: pass --hfov')
    elif method == "face" or (method == "auto" and cfg.get("mode") == "avatar"):
        rec = estimate_from_detections(_detect_spread(ctx, index["frames"], FACE_FRAMES), W, H)
        if rec is None:
            ctx.log(f"[intrinsics] fewer than {MIN_FACE_FRAMES} frames show a face: assuming {FACE_DEFAULT_HFOV:g} degrees")
            rec = intrinsics_record(W, H, FACE_DEFAULT_HFOV, "default")
        elif not rec["confident"]:
            ctx.log(f"[intrinsics] WARNING: the field of view is poorly constrained by this footage (cost rises only "
                    f"{100 * rec['rms_rise']:.1f}% at 1.5x off; typical of long lenses). Estimate {rec['hfov_deg']:.1f} "
                    "degrees; pass --hfov if you know it.")
    elif method == "auto":
        rec = intrinsics_record(W, H, SCENE_DEFAULT_HFOV, "default")
    else:
        raise ValueError(f"unknown intrinsics method {method!r} (fixed, face or auto)")
    write_json(ctx.dir("intrinsics") / "intrinsics.json", rec)
    return {"hfov_deg": round(rec["hfov_deg"], 2), "fx": round(rec["fx"], 1), "method": rec["method"],
            **({"confident": rec["confident"]} if "confident" in rec else {})}
