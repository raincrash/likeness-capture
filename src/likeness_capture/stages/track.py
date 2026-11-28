"""track (avatar mode): MediaPipe face landmarks -> ICT identity, expression weights and a PnP camera per
frame -> ``track/track.json`` (format in core.artifacts).

MediaPipe's Face Landmarker runs over the ingest frames in order (VIDEO mode, timestamps from frames.json).
The neutral face is calibrated on the first 1.5 s, as in likeness, then every frame is driven with
likeness-splat's capture settings and its camera refined by PnP with the intrinsics stage's camera
(``ict.tracker.track_faces``). Held-out frames are tracked too (they need cameras and weights) but don't
shape the identity. The MediaPipe model must already be on disk (``likeness-capture fetch
mediapipe-face-landmarker``); nothing is downloaded.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .. import models
from ..core.artifacts import frames_index, read_json, read_rgb, write_json
from ..core.pipeline import Context, stage
from ..core.weights import resolve
from ..ict import mediapipe_face
from ..ict.driver import CAPTURE_DRIVE
from ..ict.model import load_landmark_model
from ..ict.tracker import Intrinsics, track_faces

#: Seconds of (hopefully neutral) face at the start of the clip used for calibration.
CALIBRATION_S = 1.5


@stage("track", config=("mode", "track_smoothing"), depends=("ingest", "intrinsics"), enabled=lambda cfg: cfg["mode"] == "avatar")
def run(ctx: Context) -> dict:
    task = resolve("mediapipe-face-landmarker", "face_landmarker.task")
    allow = ctx.cfg.get("allow_noncommercial", False)
    ctx.licenses.use(models.FACE_LANDMARKER, allow_noncommercial=allow)
    ctx.licenses.use(models.ICT_FACEKIT, allow_noncommercial=allow)

    index = frames_index(ctx.work)
    frames = index["frames"]
    W, H = int(index["width"]), int(index["height"])
    k = read_json(ctx.work / "intrinsics" / "intrinsics.json")
    folder = ctx.work / "ingest" / "frames"
    times = [float(f["time"]) for f in frames]
    images = (read_rgb(folder / f["file"]) for f in frames)
    detections = list(mediapipe_face.detect_frames(task, images, [t * 1000 for t in times]))

    track = track_faces(
        load_landmark_model(), detections, times, [f["index"] for f in frames], W, H,
        Intrinsics(k["fx"], k["fy"], k["cx"], k["cy"]), calibration_s=CALIBRATION_S,
        options=replace(CAPTURE_DRIVE, smoothing=float(ctx.cfg.get("track_smoothing", CAPTURE_DRIVE.smoothing))),
        holdout=[bool(f.get("holdout")) for f in frames],
    )
    write_json(ctx.dir("track") / "track.json", track)
    ok = [f for f in track["frames"] if f["ok"]]
    return {
        "frames": len(frames),
        "faces": sum(d is not None for d in detections),
        "ok": len(ok),
        "reproj_px": round(float(np.mean([f["reproj_px"] for f in ok])), 3) if ok else None,
    }
