"""segment stage: a binary subject mask per frame, from SAM 2.1 (MLX) propagated through the video.

Prompt (``cfg["prompt"]``), in ingest-frame pixels:
  "x,y"           a positive click on frame 0
  "x0,y0,x1,y1"   a box on frame 0
  "auto"          avatar mode: a head box from the first frame the tracker got (track.json landmarks), grown
                  upwards for hair and sideways for ears, plus a click on the nose tip; scene mode: a click at
                  the centre of frame 0.

From the prompted frame the object is propagated backwards to frame 0, then forwards to the end. In avatar
mode a frame whose mask area falls below ``COLLAPSE`` x the running median is re-prompted with the head box
from its own landmarks (when the tracker has that frame), at most ``MAX_REPROMPTS`` times.

Reads  ingest/frames/NNNNNN.png, track/track.json (avatar mode, prompt "auto")
Writes segment/masks/NNNNNN.png (L uint8, 0 or 255)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..core.artifacts import frame_name, read_gray, read_json, read_rgb, write_image
from ..core.pipeline import Context, stage
from ..core.roi import head_box, head_roi, shift_prompt
from ..core.weights import card_for, resolve
from ..models.sam2 import Sam2Video, Sam2VideoModel
from ..models.sam2.convert import load

NOSE_TIP = 1  # MediaPipe face-mesh landmark indices
FOREHEAD_TOP = 10
HAIR_CLICK_UP = 0.15  # a second click this fraction of the landmark box height above the forehead top
COLLAPSE = 0.3  # re-prompt when the mask area drops below this fraction of the running median
MAX_REPROMPTS = 20
MIN_REPROMPT_GAP = 5  # frames between re-prompts
MAX_COND_FRAMES = 4  # prompted frames the memory attends to (closest in time)


def parse_prompt(text: str) -> dict:
    """``"x,y"`` -> a positive point; ``"x0,y0,x1,y1"`` -> a box. Returns add_prompt keyword arguments."""
    vals = [float(v) for v in text.replace(" ", "").split(",")]
    if len(vals) == 2:
        return {"points": [vals], "labels": [1]}
    if len(vals) == 4:
        x0, y0, x1, y1 = vals
        return {"box": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]}
    raise ValueError(f'prompt must be "auto", "x,y" or "x0,y0,x1,y1", got {text!r}')


def head_prompt(landmarks: np.ndarray, width: int, height: int) -> dict:
    """(478, 2) face-mesh landmarks (px) -> a head-and-hair box plus positive clicks on the nose tip and just
    above the forehead. With the nose click alone SAM 2.1 tends to pick the face-skin sub-mask and drop the
    hair (seen on INSTA person_0004); the forehead click is on hair or scalp, both of which belong to the head."""
    lm = np.asarray(landmarks, np.float32)
    bh = float(lm[:, 1].max() - lm[:, 1].min())
    box = head_box(lm, width, height).tolist()
    hair = [float(lm[FOREHEAD_TOP, 0]), float(max(0.0, lm[FOREHEAD_TOP, 1] - HAIR_CLICK_UP * bh))]
    return {"box": [float(v) for v in box], "points": [[float(v) for v in lm[NOSE_TIP]], hair], "labels": [1, 1]}


def segment_frames(sam: Sam2Video, frames: list[Path], out_dir: Path, prompt_frame: int, prompt: dict,
                   reprompt: Callable[[int], dict | None] = lambda t: None,
                   log: Callable[[str], None] = print) -> dict:
    """Track the prompted object through ``frames`` and write ``out_dir/NNNNNN.png`` masks (0 / 255).

    ``reprompt(t)`` returns add_prompt arguments for frame ``t`` (or None) and is consulted when the mask
    area collapses. Frames are named by their position in ``frames``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sam.init(frames)
    n = len(frames)
    areas: dict[int, float] = {}
    reprompted: list[int] = []

    def emit(t: int, logits: np.ndarray) -> None:
        mask = logits > 0
        if areas:
            med = float(np.median(list(areas.values())))
            gap_ok = not reprompted or min(abs(t - r) for r in reprompted) >= MIN_REPROMPT_GAP
            if mask.mean() < COLLAPSE * med and len(reprompted) < MAX_REPROMPTS and gap_ok:
                kw = reprompt(t)
                if kw is not None:
                    mask = sam.add_prompt(t, **kw) > 0
                    reprompted.append(t)
                    log(f"[segment] re-prompted frame {t} (area {mask.mean():.3f}, median {med:.3f})")
        areas[t] = float(mask.mean())
        write_image(out_dir / frame_name(t), mask.astype(np.uint8) * 255)
        if len(areas) % 100 == 0:
            log(f"[segment] {len(areas)}/{n} frames")

    emit(prompt_frame, sam.add_prompt(prompt_frame, **prompt))
    for t, logits in sam.propagate(start=prompt_frame, reverse=True):
        if t != prompt_frame:
            emit(t, logits)
    if prompt_frame + 1 < n:
        for t, logits in sam.propagate(start=prompt_frame + 1):
            emit(t, logits)
    return {"frames": n, "mean_area": float(np.mean(list(areas.values()))), "prompt_frame": prompt_frame,
            "reprompted": reprompted}


def _load_model(name: str, dtype: str) -> Sam2VideoModel:
    """Pretrained SAM 2.1 from local weights (``resolve`` raises if they are absent; nothing is downloaded)."""
    return load(resolve(name), dtype=dtype)


@stage("segment", config=("segment_model", "prompt", "mode", "head_crop", "dtype"), depends=("ingest", "track"))
def run(ctx: Context) -> dict:
    name = ctx.cfg["segment_model"]
    frames = sorted((ctx.work / "ingest" / "frames").glob("*.png"))
    if not frames:
        raise FileNotFoundError("no frames: run ingest first")
    if name == "input":
        return _masks_from_input(ctx, frames)
    ctx.licenses.use(card_for(name), allow_noncommercial=ctx.cfg["allow_noncommercial"])
    with Sam2Video(_load_model(name, ctx.cfg["dtype"]), max_cond_frames=MAX_COND_FRAMES) as sam:
        return _segment(ctx, sam, frames)


def _segment(ctx: Context, sam: Sam2Video, frames: list[Path]) -> dict:
    h, w = _frame_size(frames[0])

    text = str(ctx.cfg["prompt"]).strip().lower()
    reprompt = lambda t: None  # noqa: E731
    track = None
    if text != "auto":
        prompt_frame, prompt = 0, parse_prompt(text)
    elif ctx.cfg["mode"] == "avatar":
        track = read_json(ctx.work / "track" / "track.json")
        ok = {f["index"]: f["landmarks2d"] for f in track["frames"] if f.get("ok")}
        if not ok:
            raise RuntimeError("segment: the face tracker found no face; pass --prompt x,y or a box")
        prompt_frame = min(ok)
        prompt = head_prompt(ok[prompt_frame], w, h)

        def reprompt(t: int) -> dict | None:
            return head_prompt(ok[t], w, h) if t in ok else None
    else:
        prompt_frame, prompt = 0, {"points": [[w / 2, h / 2]], "labels": [1]}

    use_roi = text == "auto" and ctx.cfg["mode"] == "avatar" and ctx.cfg.get("head_crop", True)
    roi = head_roi(track, w, h) if use_roi else None
    if roi is None:
        ctx.log(f"[segment] {len(frames)} frames at {w}x{h}, prompt on frame {prompt_frame}: {prompt}")
        return segment_frames(sam, frames, ctx.dir("segment") / "masks", prompt_frame, prompt, reprompt, ctx.log)
    return _segment_in_roi(ctx, sam, frames, roi, (w, h), prompt_frame, prompt, reprompt)


def _segment_in_roi(ctx: Context, sam: Sam2Video, frames: list[Path], roi: tuple[int, int, int, int],
                    size: tuple[int, int], prompt_frame: int, prompt: dict,
                    reprompt: Callable[[int], dict | None]) -> dict:
    """Segment on a fixed head crop (see core.roi), so SAM sees the head at its full input resolution, then
    paste the masks back into full frames."""
    x0, y0, x1, y1 = roi
    w, h = size
    work = ctx.dir("segment")
    crops = work / "roi_frames"
    crops.mkdir(exist_ok=True)
    for f in frames:
        write_image(crops / f.name, read_rgb(f)[y0:y1, x0:x1])
    ctx.log(f"[segment] {len(frames)} frames, head crop {x1 - x0}x{y1 - y0} at ({x0}, {y0}) of {w}x{h}, "
            f"prompt on frame {prompt_frame}")
    crop_masks = work / "roi_masks"
    summary = segment_frames(sam, sorted(crops.glob("*.png")), crop_masks, prompt_frame,
                             shift_prompt(prompt, x0, y0),
                             lambda t: (lambda kw: shift_prompt(kw, x0, y0) if kw else None)(reprompt(t)), ctx.log)
    full = np.zeros((h, w), np.uint8)
    for f in frames:
        full[:] = 0
        full[y0:y1, x0:x1] = read_gray(crop_masks / f.name)
        write_image(work / "masks" / f.name, full)
    for d in (crops, crop_masks):
        for p in d.iterdir():
            p.unlink()
        d.rmdir()
    summary["mean_area"] = summary["mean_area"] * (x1 - x0) * (y1 - y0) / (w * h)
    return {**summary, "roi": [x0, y0, x1, y1]}


def _frame_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.height, im.width


INPUT_THRESHOLD = 12  # 0..255: brighter than this in any channel counts as subject


def input_mask(rgb: np.ndarray) -> np.ndarray:
    """Mask of footage already segmented onto black (research datasets such as INSTA): the largest connected
    region of non-black pixels, with enclosed holes filled. (H, W) uint8, 0 or 255."""
    import cv2

    fg = (rgb.max(-1) > INPUT_THRESHOLD).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return np.zeros(fg.shape, np.uint8)
    keep = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    # Background = what a flood fill from outside reaches; padding by 1 px makes (0, 0) background even when
    # the subject touches the frame's corner.
    holes = cv2.floodFill(np.pad(keep * 255, 1), None, (0, 0), 255)[1][1:-1, 1:-1]
    return np.where((keep > 0) | (holes == 0), 255, 0).astype(np.uint8)


def _masks_from_input(ctx: Context, frames: list[Path]) -> dict:
    """``--segment-model input``: the frames are already segmented onto black; use that as the mask."""
    out = ctx.dir("segment") / "masks"
    out.mkdir(parents=True, exist_ok=True)
    areas = []
    for f in frames:
        m = input_mask(read_rgb(f))
        write_image(out / f.name, m)
        areas.append(float((m > 0).mean()))
    return {"frames": len(frames), "mean_area": float(np.mean(areas)), "source": "input (segmented onto black)"}
