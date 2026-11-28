import cv2
import numpy as np
from conftest import make_ctx, texture

from likeness_capture.core.artifacts import frame_name, read_gray, write_image, write_json
from likeness_capture.stages import smooth

H, W, N, R = 120, 160, 16, 26


def disc_scene(t: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame t and its true alpha: a textured disc moving right 4 px/frame, and a static textured block (a
    "torso") at the bottom with alpha 0.5, over a static textured background."""
    bg = texture(H, W, seed=2)
    fg = texture(H, W + 4 * N, seed=3)[:, 4 * (N - t): 4 * (N - t) + W]  # the disc's texture moves with it
    cx, cy = 45 + 4 * t, 60
    gt = np.zeros((H, W), np.float32)
    cv2.circle(gt, (cx, cy), R, 1.0, -1, lineType=cv2.LINE_AA)
    gt[100:, 20:140] = 0.5  # semi-transparent, like hair, so the noise is not clipped
    fg[100:] = texture(H, W, seed=4)[100:]
    rgb = (bg * (1 - gt[..., None]) + fg * gt[..., None]).astype(np.uint8)
    return rgb, gt


def noisy(gt: np.ndarray, rng) -> np.ndarray:
    """A flickering matte: per-pixel noise plus a randomly jittered edge."""
    blur = cv2.GaussianBlur(gt, (0, 0), rng.uniform(0.5, 2.0))
    a = blur + rng.normal(0, 0.12, gt.shape) * (blur > 0.02)
    return np.clip(a * 255, 0, 255).astype(np.uint8)


def test_smooth_reduces_flicker_without_ghosting(tmp_path):
    ctx = make_ctx(tmp_path)
    rng = np.random.default_rng(0)
    frames, gts, raws = [], [], []
    for t in range(N):
        rgb, gt = disc_scene(t)
        raw = noisy(gt, rng)
        write_image(ctx.work / "ingest" / "frames" / frame_name(t), rgb)
        write_image(ctx.work / "matte" / "alpha" / frame_name(t), raw)
        frames.append({"index": t, "file": frame_name(t), "source_index": t, "time": t / 30, "sharpness": 1.0})
        gts.append(gt)
        raws.append(raw / 255.0)
    write_json(ctx.work / "ingest" / "frames.json",
               {"fps": 30, "width": W, "height": H, "source_frames": N, "frames": frames})

    summary = smooth.run(ctx)
    assert summary["source"] == "matte" and summary["frames"] == N
    assert summary["flicker_after"] < 0.6 * summary["flicker_before"]

    out = [read_gray(ctx.work / "smooth" / "alpha" / frame_name(t)) / 255.0 for t in range(N)]
    # The static semi-transparent block gets closer to the truth (the noise averages out).
    block = (slice(104, None), slice(24, 136))
    err_raw = np.mean([np.abs(r - g)[block].mean() for r, g in zip(raws[4:], gts[4:])])
    err_smooth = np.mean([np.abs(s - g)[block].mean() for s, g in zip(out[4:], gts[4:])])
    assert err_smooth < 0.6 * err_raw

    # No ghost: the area the disc has just left (behind its trailing edge) stays transparent.
    t = N - 1
    trail = np.zeros((H, W), np.uint8)
    cv2.circle(trail, (45 + 4 * (t - 3), 60), R, 1, -1)
    trail = (trail > 0) & (gts[t] == 0)
    assert trail.sum() > 100
    assert out[t][trail].mean() < 0.05


def test_smooth_falls_back_to_segment_masks(tmp_path):
    ctx = make_ctx(tmp_path)
    frames = []
    for t in range(3):
        rgb, gt = disc_scene(t)
        write_image(ctx.work / "ingest" / "frames" / frame_name(t), rgb)
        write_image(ctx.work / "segment" / "masks" / frame_name(t), (gt > 0.5).astype(np.uint8) * 255)
        frames.append({"index": t, "file": frame_name(t), "source_index": t, "time": 0, "sharpness": 1.0})
    write_json(ctx.work / "ingest" / "frames.json", {"fps": 30, "width": W, "height": H, "source_frames": 3, "frames": frames})
    assert smooth.run(ctx)["source"] == "segment"
    assert len(list((ctx.work / "smooth" / "alpha").iterdir())) == 3
