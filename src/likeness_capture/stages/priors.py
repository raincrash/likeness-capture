"""priors stage: monocular depth and normal priors with Depth Anything V2.

For each ingest frame:
  depth    Depth Anything V2 relative inverse depth (larger = nearer), predicted at ~518 px and resized
           bicubically (as transformers' post-processing does) to the frame's resolution.
  normals  camera-space unit normals, OpenCV axes (x right, y down, z forward; normals face the camera,
           so n_z < 0 on surfaces seen head-on), from image-space gradients of the back-projected depth.

Normals are an approximation. Depth Anything predicts inverse depth only up to an unknown affine map,
d = a / z + b. We take z = 1 / d, i.e. assume the shift b is zero. The scale a does not matter: scaling every
point's depth by one factor leaves normals unchanged. A non-zero shift bends planes into curved surfaces, so
treat the normals as a smooth, roughly oriented prior, not as metric geometry. Where d is near zero (sky, far
background) the depth is clamped to 1000x the nearest point's.

Reads  ingest/frames/NNNNNN.png, intrinsics/intrinsics.json (fx, fy, cx, cy at the ingest resolution)
Writes priors/depth/NNNNNN.npz (float16 (H, W)), priors/normals/NNNNNN.npz (float16 (H, W, 3)), compressed
``depth_model == "none"`` writes nothing.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from ..core.artifacts import read_json, read_rgb, save_array
from ..core.pipeline import Context, stage
from ..core.roi import head_roi
from ..core.weights import card_for, resolve
from ..models.common import resize, to_dtype
from ..models.depth_anything import DepthAnythingForDepthEstimation, load, preprocess, resize_output_size

MIN_DISPARITY = 1e-3  # fraction of the frame's largest inverse depth; caps the depth range at 1000:1


def predict_inverse_depth(model: DepthAnythingForDepthEstimation, image: np.ndarray,
                          dtype: mx.Dtype = mx.float32) -> np.ndarray:
    """(H, W, 3) uint8 -> (H, W) float32 relative inverse depth, >= 0."""
    x = mx.array(preprocess(image)).astype(dtype)  # (1, h, w, 3), h and w multiples of 14
    d = model(x).astype(mx.float32)[..., None]  # (1, h, w, 1)
    d = resize(d, image.shape[:2], mode="cubic", align_corners=False)
    return np.maximum(np.array(d[0, ..., 0]), 0.0)


def normals_from_inverse_depth(inv_depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """(H, W) inverse depth (affine-invariant proxy, see the module docstring) -> (H, W, 3) unit normals.

    Back-projects every pixel to P = z * ((u - cx) / fx, (v - cy) / fy, 1) with z = 1 / d and takes
    n = dP/dv x dP/du (central differences), flipped where needed so that n . P < 0 (facing the camera).
    """
    h, w = inv_depth.shape
    d = inv_depth.astype(np.float32)
    peak = float(d.max())
    if peak <= 0:  # no depth signal: a fronto-parallel plane
        return np.broadcast_to(np.array([0, 0, -1], np.float32), (h, w, 3)).copy()
    z = 1.0 / np.maximum(d, MIN_DISPARITY * peak)
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    p = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=-1)  # (H, W, 3)
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))  # dP/dv x dP/du
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    n *= np.where((n * p).sum(-1, keepdims=True) > 0, -1.0, 1.0).astype(np.float32)
    return n


def _load_model(name: str, dtype: str) -> DepthAnythingForDepthEstimation:
    """Pretrained Depth Anything from local weights (``resolve`` raises if they are absent; nothing is downloaded)."""
    return load(resolve(name), dtype=dtype)


@stage("priors", config=("depth_model", "dtype", "mode", "head_crop"), depends=("ingest", "intrinsics", "track"))
def run(ctx: Context) -> dict:
    name = ctx.cfg["depth_model"]
    if name == "none":
        return {"skipped": True}
    frames = sorted((ctx.work / "ingest" / "frames").glob("*.png"))
    k = read_json(ctx.work / "intrinsics" / "intrinsics.json")
    ctx.licenses.use(card_for(name), allow_noncommercial=ctx.cfg["allow_noncommercial"])
    model = _load_model(name, ctx.cfg["dtype"])
    dtype = to_dtype(ctx.cfg["dtype"])
    depth_dir = ctx.dir("priors") / "depth"
    normals_dir = ctx.dir("priors") / "normals"
    depth_dir.mkdir(exist_ok=True)
    normals_dir.mkdir(exist_ok=True)
    roi = _avatar_roi(ctx)
    for f in frames:
        image = read_rgb(f)
        h, w = image.shape[:2]
        # Intrinsics are stored at the ingest resolution; rescale defensively if a frame differs.
        sx, sy = w / k.get("width", w), h / k.get("height", h)
        fx, fy, cx, cy = k["fx"] * sx, k["fy"] * sy, k["cx"] * sx, k["cy"] * sy
        if roi is None:
            inv = predict_inverse_depth(model, image, dtype)
            normals = normals_from_inverse_depth(inv, fx, fy, cx, cy)
        else:
            # Head crop (core.roi): the model sees the head at its full input size. Outside the crop the
            # depth is 0 (unknown) and the normals are zero vectors.
            x0, y0, x1, y1 = roi
            crop_inv = predict_inverse_depth(model, image[y0:y1, x0:x1], dtype)
            inv = np.zeros((h, w), np.float32)
            normals = np.zeros((h, w, 3), np.float32)
            inv[y0:y1, x0:x1] = crop_inv
            normals[y0:y1, x0:x1] = normals_from_inverse_depth(crop_inv, fx, fy, cx - x0, cy - y0)
        save_array(depth_dir / f.stem, inv.astype(np.float16))
        save_array(normals_dir / f.stem, normals.astype(np.float16))
    if not frames:
        model_input = None
    elif roi is None:
        model_input = list(resize_output_size(h, w))
    else:
        model_input = list(resize_output_size(roi[3] - roi[1], roi[2] - roi[0]))
    return {"frames": len(frames), "model": name, "model_input_hw": model_input,
            **({"roi": list(roi)} if roi else {})}


def _avatar_roi(ctx: Context) -> tuple[int, int, int, int] | None:
    """The head crop in avatar mode (None in scene mode, or when the head already fills the frame)."""
    track_path = ctx.work / "track" / "track.json"
    if ctx.cfg.get("mode") != "avatar" or not ctx.cfg.get("head_crop", True) or not track_path.exists():
        return None
    meta = read_json(ctx.work / "ingest" / "frames.json")
    return head_roi(read_json(track_path), int(meta["width"]), int(meta["height"]))
