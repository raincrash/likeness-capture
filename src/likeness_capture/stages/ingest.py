"""ingest: a video file or a folder of images -> ``ingest/frames/NNNNNN.png`` + ``ingest/frames.json``.

Selection, in order:

1. ``stride``: keep every n-th source frame.
2. ``drop_blurry``: drop that fraction of the remaining frames with the lowest sharpness (variance of the
   Laplacian of the grayscale frame, measured at a fixed working size so it is comparable across inputs).
3. ``dedupe``: walk the frames in time and drop a frame whose similarity to the last *kept* frame exceeds the
   threshold. Similarity is ``1 - mean|a - b| / 255`` of small blurred grayscale thumbnails, so 1.0 means
   identical; encoder-duplicated frames and still periods score above ~0.99.
4. ``max_frames``: if more remain, subsample evenly in time.

Held-out frames: ``holdout`` frames spread over the clip with a ``holdout_guard`` window training can't use, or,
with ``holdout_tail`` N, the last N source frames (a benchmark protocol such as INSTA's last 350).

Image folders have no timing: they are given a nominal FOLDER_FPS, so the guard and skip windows count frames.
Short sources (a few seconds of video, a photo collection) hold out at most a tenth of their face frames, and the
guard and skip windows shrink by one factor until together they cover at most a quarter of the source
(``folder_windows``); long videos keep the configured defaults. All images in a folder must have the same size.

In avatar mode the selection looks at the face, not the whole frame (``face_select``, on by default): MediaPipe
finds the face in every strided frame, frames without a face are dropped (cut-aways, slides, the subject
leaving), sharpness is measured on the face crop, and a frame counts as a duplicate only if neither its
landmarks (``face_change``, mean displacement as a fraction of the face size) nor its expression
(``blend_change``, largest change of a MediaPipe blendshape score) moved enough since the last kept frame.
On upper-body footage the face is a few percent of the frame, so whole-frame measures are dominated by the
background and the torso: they keep blurry faces and drop real expression changes.

The stage streams: a first pass decodes the source once and keeps only a sharpness score and a 32x32 thumbnail
per frame; a second pass decodes again and writes only the selected frames. Frames are downscaled so the
longest side is at most ``max_side`` (by ffmpeg's area filter for video, cv2.INTER_AREA for images).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .. import models
from ..core.artifacts import frame_name, write_image, write_json
from ..core.pipeline import Context, stage
from ..core.weights import resolve

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SHARPNESS_SIDE = 512  # sharpness is measured with the frame resized to this longest side
THUMB = 32  # dedupe thumbnail size (pixels per side)
FACE_CROP = 256  # face sharpness is measured on the face crop resized to this size
FACE_CROP_SCALE = 1.2  # face crop side, as a multiple of the landmark box's larger side
HOLDOUT_FRACTION = 10  # hold out at most 1 / this of the face frames
FOLDER_FPS = 30.0  # nominal frame rate recorded for image folders (they have no timing)
FOLDER_WINDOWS = 0.25  # the held-out guard and skip windows cover at most this fraction of the source


def probe_video(path: Path) -> dict:
    """Width, height (as displayed, i.e. after the rotation ffmpeg applies on decode), fps and frame count."""
    cmd = [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)]
    info = json.loads(subprocess.run(cmd, capture_output=True, check=True, text=True).stdout)
    if not info.get("streams"):
        raise ValueError(f"{path} has no video stream")
    s = info["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rotation = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(float(sd["rotation"]))
    rotation = int(float(s.get("tags", {}).get("rotate", rotation)))
    if rotation % 180:
        w, h = h, w
    num, den = (s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    if fps <= 0:
        num, den = s.get("r_frame_rate", "30/1").split("/")
        fps = float(num) / float(den)
    return {"width": w, "height": h, "fps": fps, "frames": int(s.get("nb_frames") or 0)}


def target_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """(w, h) with the longest side capped at ``max_side``, aspect ratio kept."""
    s = min(1.0, max_side / max(width, height))
    return max(1, round(width * s)), max(1, round(height * s))


def _video_frames(path: Path, size: tuple[int, int]) -> Iterator[np.ndarray]:
    """Decode every frame (no frame-rate conversion) as (H, W, 3) uint8 RGB, one at a time."""
    w, h = size
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
           "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    # stderr goes to a file: a pipe nobody reads fills up on a chatty decoder and blocks ffmpeg.
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)
        nbytes = w * h * 3
        finished = False
        try:
            while True:
                buf = proc.stdout.read(nbytes)
                if len(buf) < nbytes:
                    finished = True
                    break
                yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        finally:
            if not finished:  # the consumer stopped early
                proc.kill()
            proc.stdout.close()
            code = proc.wait()
            log.seek(0)
            err = log.read().decode(errors="replace")
    if code != 0:
        raise RuntimeError(f"ffmpeg failed on {path} (exit {code}): {err.strip()}")


def _read_image(f: Path) -> np.ndarray:
    img = cv2.imread(str(f), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {f}")
    return img


def _image_frames(files: list[Path], native: tuple[int, int], size: tuple[int, int]) -> Iterator[np.ndarray]:
    """Decode the images as RGB at ``size``; they must all be ``native`` (w, h), the first image's size."""
    for f in files:
        img = cv2.cvtColor(_read_image(f), cv2.COLOR_BGR2RGB)
        if (img.shape[1], img.shape[0]) != native:
            raise ValueError(f"{f} is {img.shape[1]}x{img.shape[0]} but {files[0].name} is {native[0]}x{native[1]}: "
                             "an image folder must hold frames of one size (one camera)")
        if native != size:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        yield img


class Source:
    """A video or an image folder that can be decoded more than once, frame by frame."""

    def __init__(self, path: Path, max_side: int):
        self.path = Path(path)
        if self.path.is_dir():
            self.files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if not self.files:
                raise ValueError(f"no images in {self.path}")
            first = _read_image(self.files[0])
            self.kind, self.fps = "images", FOLDER_FPS
            self.width, self.height, self.count = first.shape[1], first.shape[0], len(self.files)
        else:
            info = probe_video(self.path)
            self.kind, self.fps = "video", info["fps"]
            self.width, self.height, self.count = info["width"], info["height"], info["frames"]
        self.size = target_size(self.width, self.height, max_side)

    def frames(self) -> Iterator[np.ndarray]:
        if self.kind == "images":
            return _image_frames(self.files, (self.width, self.height), self.size)
        return _video_frames(self.path, self.size)


def sharpness(rgb: np.ndarray) -> float:
    """Variance of the Laplacian of the grayscale frame at a fixed working size (higher = sharper)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    s = SHARPNESS_SIDE / max(h, w)
    if s < 1:
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def thumbnail(rgb: np.ndarray) -> np.ndarray:
    """THUMB x THUMB blurred grayscale float32 thumbnail used for duplicate detection."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(small, (3, 3), 0)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 - mean absolute difference / 255 of two thumbnails (1.0 = identical)."""
    return 1.0 - float(np.abs(a - b).mean()) / 255.0


def select(sharp: np.ndarray, thumbs: np.ndarray, *, drop_blurry: float, dedupe: float, max_frames: int) -> tuple[np.ndarray, dict]:
    """Positions (into the strided sequence) of the frames to keep, plus counts of what each filter dropped."""
    n = len(sharp)
    keep = np.ones(n, bool)
    n_blur = int(np.floor(n * drop_blurry)) if n > 1 else 0
    if n_blur:
        keep[np.argsort(sharp, kind="stable")[:n_blur]] = False
    n_dup, last = 0, None
    for i in np.flatnonzero(keep):
        if last is not None and similarity(thumbs[i], thumbs[last]) > dedupe:
            keep[i] = False
            n_dup += 1
        else:
            last = i
    idx = np.flatnonzero(keep)
    n_sub = 0
    if max_frames and len(idx) > max_frames:
        pick = np.unique(np.round(np.linspace(0, len(idx) - 1, max_frames)).astype(int))
        n_sub = len(idx) - len(pick)
        idx = idx[pick]
    return idx, {"dropped_blurry": n_blur, "dropped_duplicates": n_dup, "dropped_subsample": n_sub}


def face_sharpness(rgb: np.ndarray, landmarks: np.ndarray) -> float:
    """Variance of the Laplacian on a square crop around the face, resized to FACE_CROP (higher = sharper)."""
    x0, y0 = landmarks.min(0)
    x1, y1 = landmarks.max(0)
    side = FACE_CROP_SCALE * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h, w = rgb.shape[:2]
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if c - a < 8 or d - b < 8:
        return 0.0
    gray = cv2.cvtColor(rgb[b:d, a:c], cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (FACE_CROP, FACE_CROP), interpolation=cv2.INTER_AREA if c - a > FACE_CROP else cv2.INTER_LINEAR)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def face_change(lm_a: np.ndarray, lm_b: np.ndarray) -> float:
    """Mean landmark displacement between two frames, as a fraction of the face size (head motion included)."""
    size = float(np.ptp(lm_a, axis=0).max())
    return float(np.linalg.norm(lm_a - lm_b, axis=1).mean()) / max(size, 1e-6)


def select_faces(sharp: np.ndarray, landmarks: list[np.ndarray | None], blends: list[np.ndarray | None], *,
                 drop_blurry: float, min_change: float, min_blend_change: float,
                 max_frames: int) -> tuple[np.ndarray, dict]:
    """Avatar-mode selection (see module docstring). Positions into the strided sequence, plus drop counts."""
    has = np.array([lm is not None for lm in landmarks])
    keep = has.copy()
    faces = np.flatnonzero(has)
    n_blur = int(np.floor(len(faces) * drop_blurry)) if len(faces) > 1 else 0
    if n_blur:
        keep[faces[np.argsort(sharp[faces], kind="stable")[:n_blur]]] = False
    n_dup, last = 0, None
    for i in np.flatnonzero(keep):
        if last is not None and (face_change(landmarks[i], landmarks[last]) < min_change
                                 and float(np.abs(blends[i] - blends[last]).max()) < min_blend_change):
            keep[i] = False
            n_dup += 1
        else:
            last = i
    idx = np.flatnonzero(keep)
    n_sub = 0
    if max_frames and len(idx) > max_frames:
        pick = np.unique(np.round(np.linspace(0, len(idx) - 1, max_frames)).astype(int))
        n_sub = len(idx) - len(pick)
        idx = idx[pick]
    return idx, {"dropped_no_face": int((~has).sum()), "dropped_blurry": n_blur, "dropped_duplicates": n_dup,
                 "dropped_subsample": n_sub}


def _face_detector(ctx: Context):
    """A MediaPipe Face Landmarker session in VIDEO mode (replaced in tests)."""
    from ..ict.mediapipe_face import FaceLandmarker

    allow = ctx.cfg.get("allow_noncommercial", False)
    ctx.licenses.use(models.FACE_LANDMARKER, allow_noncommercial=allow)
    return FaceLandmarker(resolve("mediapipe-face-landmarker", "face_landmarker.task"))


def holdout_positions(times: np.ndarray, eligible: np.ndarray, n: int, skip_s: float) -> np.ndarray:
    """``n`` positions spread evenly in time over the eligible frames after the first ``skip_s`` seconds.

    Deterministic for a given source (and face detections), so every capture setting is scored on the same
    held-out source frames.
    """
    cand = np.flatnonzero(eligible & (times >= skip_s))
    if n <= 0 or not len(cand):
        return np.array([], int)
    return cand[np.unique(np.round(np.linspace(0, len(cand) - 1, min(n, len(cand)))).astype(int))]


def folder_windows(duration_s: float, n: int, guard_s: float, skip_s: float) -> tuple[float, float]:
    """(guard_s, skip_s) for a source of ``duration_s`` seconds (nominal for image folders) and ``n`` held-out
    frames: both scaled by one factor so that the skip window plus the n guard windows (2 guard_s each) cover at
    most FOLDER_WINDOWS of the source. Long videos keep the configured windows."""
    cost = skip_s + 2 * guard_s * n
    s = min(1.0, FOLDER_WINDOWS * duration_s / cost) if cost > 0 else 1.0
    return guard_s * s, skip_s * s


@stage("ingest", config=("max_side", "stride", "max_frames", "drop_blurry", "dedupe", "mode", "face_select",
                         "face_change", "blend_change", "holdout", "holdout_guard", "holdout_skip", "holdout_tail"))
def run(ctx: Context) -> dict:
    cfg = ctx.cfg
    stride = max(1, int(cfg["stride"]))
    src = Source(ctx.source, int(cfg["max_side"]))
    avatar = cfg.get("mode") == "avatar"
    by_face = avatar and cfg.get("face_select", True)
    # Avatar mode always looks for the face: held-out frames must show one, whichever selection trains.
    detector = _face_detector(ctx) if avatar else None

    # Pass 1: score every strided frame: sharpness and a thumbnail, plus the face's landmarks and expression.
    source_idx, sharp, thumbs, face_sharp, landmarks, blends = [], [], [], [], [], []
    total = 0
    try:
        for i, rgb in enumerate(src.frames()):
            total += 1
            if i % stride:
                continue
            source_idx.append(i)
            sharp.append(sharpness(rgb))
            thumbs.append(thumbnail(rgb))
            if detector is None:
                continue
            det = detector.detect(rgb, i / src.fps * 1000.0)
            if det is None:
                face_sharp.append(0.0)
                landmarks.append(None)
                blends.append(None)
            else:
                lm = det.pixels(rgb.shape[1], rgb.shape[0]).astype(np.float32)
                face_sharp.append(face_sharpness(rgb, lm))
                landmarks.append(lm)
                blends.append(np.array([v for _, v in sorted(det.blendshapes.items())], np.float32))
    finally:
        if detector is not None:
            detector.close()
    if not source_idx:
        raise ValueError(f"no frames decoded from {ctx.source}")
    n = len(source_idx)
    times = np.asarray(source_idx, float) / src.fps
    has_face = np.array([lm is not None for lm in landmarks]) if detector is not None else np.ones(n, bool)
    if avatar and not has_face.any():
        raise RuntimeError(f"no face found in {ctx.source}; for footage without a face use --scene")

    # Held-out frames (fixed, see holdout_positions) and a guard window around them that training may not use,
    # so near-identical neighbours don't leak the answer.
    tail = int(cfg.get("holdout_tail", 0))
    if tail > 0:
        # Benchmark protocol (e.g. INSTA: the last 350 frames of each video are the test set).
        usable = np.asarray(source_idx) < total - tail
        held = np.flatnonzero(~usable & has_face)
    else:
        # Short clips and small folders: at most a tenth of the face frames are held out, and the guard and skip
        # windows shrink to cover at most a quarter of the source (see folder_windows).
        n_held = min(int(cfg.get("holdout", 0)), max(1, int(has_face.sum()) // HOLDOUT_FRACTION))
        guard, skip = float(cfg.get("holdout_guard", 0.0)), float(cfg.get("holdout_skip", 0.0))
        guard, skip = folder_windows(total / src.fps, n_held, guard, skip)
        held = holdout_positions(times, has_face, n_held, skip)
        usable = np.ones(n, bool)
        for h in held:
            usable &= np.abs(times - times[h]) > guard
    pool = np.flatnonzero(usable)

    if by_face:
        sub, dropped = select_faces(np.asarray(face_sharp)[pool], [landmarks[k] for k in pool],
                                    [blends[k] for k in pool], drop_blurry=float(cfg["drop_blurry"]),
                                    min_change=float(cfg["face_change"]),
                                    min_blend_change=float(cfg["blend_change"]), max_frames=int(cfg["max_frames"]))
    else:
        sub, dropped = select(np.asarray(sharp)[pool], np.stack(thumbs)[pool], drop_blurry=float(cfg["drop_blurry"]),
                              dedupe=float(cfg["dedupe"]), max_frames=int(cfg["max_frames"]))
    train = pool[sub]
    if not len(train):
        raise RuntimeError("no training frames left after selection")
    score = np.asarray(face_sharp) if by_face else np.asarray(sharp)
    wanted = {source_idx[k]: (k, False) for k in train}
    wanted.update({source_idx[k]: (k, True) for k in held})

    # Pass 2: decode again, write the selected frames (training and held-out, in source order).
    out = ctx.dir("ingest")
    frames = []
    for i, rgb in enumerate(src.frames()):
        if i in wanted:
            k, is_held = wanted[i]
            name = frame_name(len(frames))
            write_image(out / "frames" / name, rgb)
            frames.append({"index": len(frames), "file": name, "source_index": i, "time": round(i / src.fps, 6),
                           "sharpness": round(float(score[k]), 3), "holdout": is_held})
        if len(frames) == len(wanted):
            break
    w, h = src.size
    write_json(out / "frames.json", {"fps": src.fps, "width": w, "height": h, "source_frames": total,
                                     "source_kind": src.kind, "frames": frames})
    return {"source_kind": src.kind, "source_frames": total, "after_stride": n,
            "selection": "face" if by_face else "frame", **dropped,
            "dropped_guard": int(n - len(pool) - len(held)) if len(held) and not tail else 0,
            "kept": len(train), "holdout": len(held), "width": w, "height": h, "fps": round(src.fps, 3)}
