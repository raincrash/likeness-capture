"""Head region of interest for avatar captures.

When the face is a small part of the frame (upper-body or wide shots), the neural stages see it at a fraction
of their input resolution: SAM 2.1 resizes the whole frame to 1024 px and Depth Anything to 518 px, so a face
that is 12% of a 1080p frame gets ~120 px of SAM input and ~60 px of depth. Running them on a fixed crop around
everywhere the head goes in the clip gives them the face at (up to) full model resolution instead.

The crop is fixed for the whole clip (the union over frames), so SAM's video memory sees a consistent image
geometry and the camera intrinsics only shift by the crop origin.
"""

from __future__ import annotations

import numpy as np

HAIR_UP = 0.6  # head box: up this fraction of the landmark box height (hair)
EARS_OUT = 0.15  # sideways this fraction of its width, each side (ears)
NECK_DOWN = 0.35  # down this fraction of its height (jaw line, upper neck)
PAD = 0.15  # the union is padded by this fraction of its size on each side
MAX_AREA = 0.5  # if the padded union covers more than this fraction of the frame, don't crop


def head_box(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """(478, 2) face-mesh landmarks (px) -> head box [x0, y0, x1, y1] (px), clipped to the frame."""
    lm = np.asarray(landmarks, np.float64)
    x0, y0 = lm.min(0)
    x1, y1 = lm.max(0)
    bw, bh = x1 - x0, y1 - y0
    return np.array([max(0.0, x0 - EARS_OUT * bw), max(0.0, y0 - HAIR_UP * bh),
                     min(width - 1.0, x1 + EARS_OUT * bw), min(height - 1.0, y1 + NECK_DOWN * bh)])


def head_roi(track: dict, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Fixed crop (x0, y0, x1, y1), exclusive end, covering the head in every tracked frame plus padding.

    None when no frame is tracked or when the crop would cover most of the frame anyway (nothing to gain).
    """
    boxes = [head_box(f["landmarks2d"], width, height) for f in track["frames"] if f.get("ok")]
    if not boxes:
        return None
    b = np.stack(boxes)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    px, py = PAD * (x1 - x0), PAD * (y1 - y0)
    x0, y0 = int(max(0, np.floor(x0 - px))), int(max(0, np.floor(y0 - py)))
    x1, y1 = int(min(width, np.ceil(x1 + px))), int(min(height, np.ceil(y1 + py)))
    if (x1 - x0) * (y1 - y0) > MAX_AREA * width * height:
        return None
    return x0, y0, x1, y1


def shift_prompt(prompt: dict, x0: float, y0: float) -> dict:
    """add_prompt arguments in frame pixels -> the same prompt in crop pixels (origin x0, y0)."""
    out = dict(prompt)
    if "box" in prompt:
        bx = prompt["box"]
        out["box"] = [bx[0] - x0, bx[1] - y0, bx[2] - x0, bx[3] - y0]
    if "points" in prompt:
        out["points"] = [[p[0] - x0, p[1] - y0] for p in prompt["points"]]
    return out
