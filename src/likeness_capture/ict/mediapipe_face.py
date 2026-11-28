"""MediaPipe Face Landmarker in VIDEO mode: 478 landmarks and 52 blendshape scores per frame.

A thin wrapper (likeness's ``src/tracker.ts``) plus the MediaPipe constants likeness uses
(``src/mpConstants.ts``). mediapipe is imported lazily, so the constants and :class:`FaceDetection`
work without the ``face`` extra.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Stable upper-face MediaPipe landmarks (nose bridge, eye corners, forehead, temples).
RIGID_LANDMARKS = [1, 4, 5, 6, 8, 9, 10, 151, 168, 195, 197, 33, 133, 362, 263, 70, 300, 105, 334, 234, 454]

#: Landmarks on FaceLandmarker.FACE_LANDMARKS_FACE_OVAL.
FACE_OVAL_LANDMARKS = [
    10, 21, 54, 58, 67, 93, 103, 109, 127, 132, 136, 148, 149, 150, 152, 162, 172, 176, 234, 251, 284, 288, 297, 323,
    332, 338, 356, 361, 365, 377, 378, 379, 389, 397, 400, 454,
]

#: Landmarks on FaceLandmarker.FACE_LANDMARKS_LIPS.
LIP_LANDMARKS = [
    0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308,
    310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415,
]

#: MediaPipe's blendshape categories (ARKit names, plus "_neutral").
MEDIAPIPE_BLENDSHAPES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
    "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]

N_LANDMARKS = 478


@dataclass
class FaceDetection:
    """One frame's MediaPipe face result.

    normalized: (478, 3) MediaPipe's raw landmarks: x right and y down in 0..1 of the image width/height,
        z relative depth (smaller = nearer) in roughly the units of x.
    blendshapes: category name -> score (0..1).
    """

    normalized: np.ndarray
    blendshapes: dict[str, float]

    def pixels(self, width: int, height: int) -> np.ndarray:
        """(478, 2) image landmarks in pixels (x right, y down)."""
        return self.normalized[:, :2] * np.array([width, height], float)

    def points(self, width: int, height: int) -> np.ndarray:
        """(478, 3) likeness's ``TrackFrame.points``: pixels from the image centre, x right, y up, z towards
        the camera (z scaled by the width, as MediaPipe's z is)."""
        n = self.normalized
        return np.stack([(n[:, 0] - 0.5) * width, -(n[:, 1] - 0.5) * height, -n[:, 2] * width], axis=1)


class FaceLandmarker:
    """MediaPipe's Face Landmarker, one face, blendshapes on, VIDEO running mode.

    ``detect`` needs increasing timestamps; like likeness's tracker, a timestamp that does not increase
    is shifted forward by one 30 fps frame past the last one.
    """

    def __init__(self, model_path: str | Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = -1
        self._offset = 0

    def detect(self, rgb: np.ndarray, timestamp_ms: float) -> FaceDetection | None:
        """rgb: (H, W, 3) uint8. Returns None when no face is found."""
        ts = int(round(timestamp_ms)) + self._offset
        if ts <= self._last_ts:
            self._offset += self._last_ts - ts + 33
            ts = int(round(timestamp_ms)) + self._offset
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect_for_video(image, ts)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        normalized = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)
        cats = res.face_blendshapes[0] if res.face_blendshapes else []
        return FaceDetection(normalized, {c.category_name: float(c.score) for c in cats})

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> FaceLandmarker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def detect_frames(
    model_path: str | Path, images: Iterable[np.ndarray], times_ms: Iterable[float]
) -> Iterator[FaceDetection | None]:
    """Runs the landmarker over frames in order (one VIDEO-mode session). images: (H, W, 3) uint8 each."""
    with FaceLandmarker(model_path) as lm:
        for rgb, t in zip(images, times_ms, strict=True):
            yield lm.detect(rgb, t)
