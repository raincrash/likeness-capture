"""matte stage: refine the binary subject masks into soft alpha mattes with ViTMatte.

For each frame:
  1. trimap from the segment mask: foreground = mask eroded by r, unknown = dilated minus eroded, rest
     background, with r = trimap_px * max(H, W) / 512 (the band keeps its size relative to the subject).
  2. ViTMatte on a crop around the unknown band's bounding box plus a margin of 2r (all the model needs to see;
     keeps 1920 px frames fast and small in memory).
  3. alpha = prediction inside the unknown band, 1 in the trimap foreground, 0 in its background.

Reads  ingest/frames/NNNNNN.png, segment/masks/NNNNNN.png
Writes matte/alpha/NNNNNN.png (L uint8)
``matte_model == "none"`` copies the masks as alpha.
"""

from __future__ import annotations

import shutil

import cv2
import mlx.core as mx
import numpy as np

from ..core.artifacts import read_gray, read_rgb, write_image
from ..core.pipeline import Context, stage
from ..core.weights import card_for, resolve
from ..models.common import to_dtype
from ..models.vitmatte import VitMatteForImageMatting, load, preprocess

UNKNOWN = 128  # trimap value of the unknown band (fg 255, bg 0), as ViTMatte was trained


def trimap_radius(trimap_px: float, mask: np.ndarray) -> int:
    """Band half-width in pixels: ``trimap_px`` for a subject 512 px across, scaled with the subject's size.

    Scaling with the subject (the mask's bounding box) rather than the frame keeps the band proportionate when
    the subject is small: a head 400 px across in a 1920 px frame gets ~10 px, not ~45 px, so nearby clutter
    (a collar, a clip-on microphone) stays outside the region ViTMatte is allowed to call foreground.
    """
    ys, xs = np.nonzero(mask)
    side = max(np.ptp(xs), np.ptp(ys)) + 1 if len(xs) else max(mask.shape[:2])
    return max(1, round(trimap_px * side / 512))


def make_trimap(mask: np.ndarray, radius: int) -> np.ndarray:
    """(H, W) mask (nonzero = subject) -> (H, W) uint8 trimap: 255 fg, 128 unknown, 0 bg.

    The unknown band is dilate(mask) - erode(mask) with a (2r+1)-wide elliptical structuring element.
    """
    m = (mask > 127).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    fg = cv2.erode(m, kernel)
    band = cv2.dilate(m, kernel) - fg
    trimap = np.zeros(mask.shape, np.uint8)
    trimap[band > 0] = UNKNOWN
    trimap[fg > 0] = 255
    return trimap


def crop_box(trimap: np.ndarray, margin: int) -> tuple[int, int, int, int] | None:
    """(y0, y1, x0, x1) around the unknown band plus ``margin``, clipped to the frame; None if there is no band."""
    ys, xs = np.nonzero(trimap == UNKNOWN)
    if len(ys) == 0:
        return None
    h, w = trimap.shape
    return (max(0, ys.min() - margin), min(h, ys.max() + 1 + margin),
            max(0, xs.min() - margin), min(w, xs.max() + 1 + margin))


def matte_frame(model: VitMatteForImageMatting, image: np.ndarray, mask: np.ndarray, radius: int,
                dtype: mx.Dtype = mx.float32) -> np.ndarray:
    """(H, W, 3) uint8 frame + (H, W) mask -> (H, W) uint8 alpha (see the module docstring)."""
    trimap = make_trimap(mask, radius)
    alpha = (trimap == 255).astype(np.float32)
    box = crop_box(trimap, margin=2 * radius)
    if box is not None:
        y0, y1, x0, x1 = box
        x = preprocess(image[y0:y1, x0:x1], trimap[y0:y1, x0:x1])  # (1, Hp, Wp, 4), padded to 32
        pred = np.array(model(mx.array(x).astype(dtype)).astype(mx.float32))[0, : y1 - y0, : x1 - x0, 0]
        band = trimap[y0:y1, x0:x1] == UNKNOWN
        alpha[y0:y1, x0:x1][band] = pred[band]
    return np.round(np.clip(alpha, 0, 1) * 255).astype(np.uint8)


def _load_model(name: str, dtype: str) -> VitMatteForImageMatting:
    """Pretrained ViTMatte from local weights (``resolve`` raises if they are absent; nothing is downloaded)."""
    return load(resolve(name), dtype=dtype)


@stage("matte", config=("matte_model", "trimap_px", "trimap_scale", "dtype"), depends=("segment",))
def run(ctx: Context) -> dict:
    frames = sorted((ctx.work / "ingest" / "frames").glob("*.png"))
    masks_dir = ctx.work / "segment" / "masks"
    out = ctx.dir("matte") / "alpha"
    out.mkdir(parents=True, exist_ok=True)
    name = ctx.cfg["matte_model"]
    if name == "none":
        for f in frames:
            shutil.copyfile(masks_dir / f.name, out / f.name)
        return {"frames": len(frames), "model": "none"}

    ctx.licenses.use(card_for(name), allow_noncommercial=ctx.cfg["allow_noncommercial"])
    model = _load_model(name, ctx.cfg["dtype"])
    dtype = to_dtype(ctx.cfg["dtype"])
    unknown = 0.0
    for f in frames:
        mask = read_gray(masks_dir / f.name)
        radius = trimap_radius(ctx.cfg["trimap_px"], mask if ctx.cfg.get("trimap_scale", "subject") == "subject"
                               else np.ones(mask.shape, bool))
        alpha = matte_frame(model, read_rgb(f), mask, radius, dtype)
        unknown += float(((alpha > 0) & (alpha < 255)).mean())
        write_image(out / f.name, alpha)
    return {"frames": len(frames), "model": name, "soft_fraction": round(unknown / max(1, len(frames)), 4)}
