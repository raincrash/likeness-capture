"""smooth: temporally stabilise the alpha mattes with optical flow -> ``smooth/alpha/NNNNNN.png``.

A recursive, motion-compensated filter. For frame t with raw alpha ``a_t`` and the previous *smoothed* alpha
``s_{t-1}``:

    b      = flow t -> t-1 (DIS optical flow on grayscale), f = flow t-1 -> t
    warped = s_{t-1} sampled at x + b(x)                          (the history, moved onto frame t)
    w_occ  = exp(-|b + f(x + b)|^2 / (0.01 (|b|^2 + |f(x + b)|^2) + 0.5))
             forward-backward consistency (Sundaram et al. 2010, softened): ~0 where x is occluded or
             disoccluded between the two frames, or where the flow is unreliable
    w_rgb  = exp(-(box5(mean_c |I_t - I_{t-1}(x + b)|) / RGB_TOL)^2)
             photometric check of the warp: RGB difference (0..255) averaged over a 5x5 window so that a
             wrong warp rarely matches by chance
    w_a    = exp(-((a_t - warped) / ALPHA_TOL)^2)
             alpha agreement: matte noise is small, so a large disagreement is a real change (an edge that
             moved, a disocclusion the flow missed) and the current matte should win
    w      = HISTORY * w_occ * w_rgb * w_a, and 0 where x + b falls outside frame t-1
    s_t    = (1 - w) a_t + w warped

so moving edges follow the flow instead of ghosting, and where the flow can't be trusted the raw matte wins.

Flicker metric (reported before and after): the mean absolute frame-to-frame alpha difference, in alpha units
(0..1), over *static* pixels (flow magnitude < 0.5 px and forward-backward consistent), where any change of
alpha is flicker rather than motion. Pixels that are background (alpha 0) in both frames are excluded so the
number isn't diluted by empty background.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..core.artifacts import frame_name, frames_index, read_gray, read_rgb, write_image
from ..core.pipeline import Context, stage

HISTORY = 0.75  # largest weight given to the warped history (0 = no smoothing)
FLOW_SIDE = 640  # optical flow is computed with the longest side resized to at most this
RGB_TOL = 10.0  # photometric tolerance of the warp (mean RGB difference, 0..255)
ALPHA_TOL = 0.35  # alpha disagreement (0..1) at which the history's weight has dropped to 1/e
STATIC_PX = 0.5  # flow magnitude (full-resolution px) below which a pixel counts as static


class FlowSmoother:
    """Stateful recursive alpha filter; feed frames in order with :meth:`step`."""

    def __init__(self) -> None:
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.prev_rgb: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.prev_raw: np.ndarray | None = None
        self.prev_smooth: np.ndarray | None = None
        self.flicker_before: list[float] = []
        self.flicker_after: list[float] = []

    def _flow(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Flow from gray image a to b at full resolution, computed at <= FLOW_SIDE."""
        h, w = a.shape
        s = min(1.0, FLOW_SIDE / max(h, w))
        if s < 1:
            size = (round(w * s), round(h * s))
            a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
            b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
        flow = self.dis.calc(a, b, None)
        if s < 1:
            flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / s
        return flow

    def step(self, rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Smooth one frame. ``rgb`` (H, W, 3) uint8, ``alpha`` (H, W) uint8 -> smoothed (H, W) uint8."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        a = alpha.astype(np.float32) / 255.0
        if self.prev_gray is None:
            s = a
        else:
            h, w = gray.shape
            back = self._flow(gray, self.prev_gray)
            fwd = self._flow(self.prev_gray, gray)
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            mx, my = gx + back[..., 0], gy + back[..., 1]
            inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
            fwd_at = cv2.remap(fwd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            fb = np.sum((back + fwd_at) ** 2, -1)
            mag = np.sum(back**2, -1) + np.sum(fwd_at**2, -1)
            w_occ = np.exp(-fb / (0.01 * mag + 0.5))
            warped_rgb = cv2.remap(self.prev_rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            diff = cv2.blur(np.abs(rgb.astype(np.float32) - warped_rgb).mean(-1), (5, 5))
            w_rgb = np.exp(-((diff / RGB_TOL) ** 2))
            warped = cv2.remap(self.prev_smooth, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_a = np.exp(-(((a - warped) / ALPHA_TOL) ** 2))
            wgt = HISTORY * w_occ * w_rgb * w_a * inside
            s = (1 - wgt) * a + wgt * warped

            static = (np.sqrt(np.sum(back**2, -1)) < STATIC_PX) & (w_occ > 0.5)
            static &= (a > 0) | (self.prev_raw > 0)
            if static.any():
                self.flicker_before.append(float(np.abs(a - self.prev_raw)[static].mean()))
                static_s = static & ((s > 0) | (self.prev_smooth > 0))
                self.flicker_after.append(float(np.abs(s - self.prev_smooth)[static_s].mean()) if static_s.any() else 0.0)
        self.prev_rgb, self.prev_gray = rgb.astype(np.float32), gray
        self.prev_raw, self.prev_smooth = a, s.astype(np.float32)
        return np.clip(np.round(s * 255), 0, 255).astype(np.uint8)

    def flicker(self) -> tuple[float, float]:
        """(before, after) mean static-region flicker over the sequence so far."""
        mean = lambda v: float(np.mean(v)) if v else 0.0  # noqa: E731
        return mean(self.flicker_before), mean(self.flicker_after)


@stage("smooth", depends=("ingest", "segment", "matte"), enabled=lambda cfg: bool(cfg["smooth"]))
def run(ctx: Context) -> dict:
    src = next((d for d in (ctx.work / "matte" / "alpha", ctx.work / "segment" / "masks")
                if d.is_dir() and any(d.iterdir())), None)
    if src is None:
        raise FileNotFoundError("smooth needs matte/alpha or segment/masks: run segment (and matte) first")
    frames = frames_index(ctx.work)["frames"]
    frame_dir = ctx.work / "ingest" / "frames"
    out = ctx.dir("smooth") / "alpha"
    smoother = FlowSmoother()
    for f in frames:
        name = frame_name(f["index"])
        write_image(out / name, smoother.step(read_rgb(frame_dir / f["file"]), read_gray(src / name)))
    before, after = smoother.flicker()
    return {"source": src.parent.name, "frames": len(frames), "flicker_before": round(before, 5),
            "flicker_after": round(after, 5)}
