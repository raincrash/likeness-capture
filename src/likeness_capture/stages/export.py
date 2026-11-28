"""export: write the training datasets into ``<out>/`` (not .work/), one per entry of ``cfg["formats"]``.

``likeness-splat`` (avatar mode) -> ``<out>/frames.json`` + ``<out>/NNNNNN.png``
    The format of likeness-splat's src/dataset.ts, read by its trainer/likeness_splat/data.py, so
    ``likeness-splat-train <out>`` works. Each tracked frame (``ok`` true) is cropped square around the face
    with exactly the rule of likeness-splat's src/captureVideo.ts:

        (x0, y0, x1, y1) = bounding box of the 2D face landmarks (px)
        side = 2.1 * max(x1 - x0, y1 - y0)                         about twice the face's height
        centre = ((x0 + x1) / 2, (y0 + y1) / 2 - 0.12 * side)      a little above the face (room for hair)
        crop = [centre - side / 2, centre + side / 2], resized to size x size (s = size / side)

    and the intrinsics follow the crop: fx' = s fx, fy' = s fy, cx' = s (cx - x_crop), cy' = s (cy - y_crop).
    Pixel coordinates are continuous with pixel i covering [i, i + 1) (the canvas and gsplat convention); the
    image resampling uses the same mapping. The crop may extend past the frame; that part is transparent black.
    RGBA PNGs, alpha = the best matte (``artifacts.alpha_dir``). The frames ingest held out (``holdout``) are
    split "test", and their face regions go to ``eval/`` (see ``face_region``) for scoring. Without held-out
    frames every ``test_every``-th exported frame (i % test_every == test_every - 1) is "test", as capture.ts
    and captureVideo.ts do, and no ``eval/`` is written: those frames' neighbours are in training, so they
    are not a held-out set.

``nerfstudio`` -> ``<out>/transforms.json`` + ``images/`` (+ ``masks/``, ``depth/``)
    Full (ingest-resolution) frames as RGBA PNGs, one shared OPENCV camera, and per-frame OpenGL
    camera-to-world matrices (x right, y up, z backwards): ``c2w = [[R^T, -R^T t], [0, 1]] @ diag(1, -1, -1, 1)``
    from the OpenCV world-to-camera (R_wc, t_wc). In avatar mode the world is ICT model space (metres, y up)
    and cameras come from track.json; in scene mode they come from cameras/cameras.json. ``mask_path`` (binary
    alpha) is written when an alpha exists and ``depth_file_path`` when depth priors exist: a 16-bit PNG (what
    nerfstudio's depth loader reads besides float .npy, at a quarter of float32's size) holding
    round(depth / depth_scale), with ``depth_scale`` = the frame's max depth / 65535 stored per frame, 0 =
    unknown. The depth is *relative inverse* depth (larger = nearer), flagged by
    ``"depth_kind": "relative_inverse"``. When ingest held frames out, ``train_filenames`` lists the others
    and ``val_filenames`` / ``test_filenames`` the held-out ones (nerfstudio's dataparser reads these keys and
    wants all three once any is present); without held-out frames there are no split keys.

``colmap`` (scene mode) -> ``<out>/sparse/0/{cameras,images,points3D}.txt`` + ``images/``
    COLMAP text format: one camera (the model SfM solved), world-to-camera poses as (qw, qx, qy, qz, t),
    image names relative to ``images/``, and the SfM points with their colours (tracks left empty). When ingest
    held frames out, ``sparse/0/test.txt`` lists their image names, one per line; the model itself still holds
    every registered frame (SfM needs them all), so a trainer must leave these out of training.

The export only ever deletes what an earlier export wrote: it records every path it writes in
``.work/export-written.json`` (outside .work/export/, which the pipeline clears before the stage runs) and
removes exactly those paths before writing again. Other files in ``<out>`` are left alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..core.artifacts import (alpha_dir, frame_name, frames_index, load_array, read_gray, read_json, read_rgb,
                              write_image, write_json)
from ..core.pipeline import Context, stage

GL_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # flips camera y and z: OpenCV <-> OpenGL camera axes


# --- the face crop (likeness-splat/src/captureVideo.ts) -------------------------------------------------------


def face_crop(landmarks: np.ndarray) -> tuple[float, float, float]:
    """(x, y, side) of the square crop around 2D face landmarks (N, 2) px, as captureVideo.ts computes it."""
    lm = np.asarray(landmarks, np.float64)
    x0, y0 = lm.min(0)
    x1, y1 = lm.max(0)
    side = 2.1 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.12 * side
    return float(cx - side / 2), float(cy - side / 2), float(side)


def full_crop(width: int, height: int) -> tuple[float, float, float]:
    """The centred square of the frame, for footage already framed on the face (e.g. research datasets)."""
    side = float(min(width, height))
    return (width - side) / 2, (height - side) / 2, side


def crop_intrinsics(fx: float, fy: float, cx: float, cy: float, crop: tuple[float, float, float], size: int) -> dict:
    """Intrinsics after cropping (x, y, side) and resizing to size x size."""
    x, y, side = crop
    s = size / side
    return {"fx": fx * s, "fy": fy * s, "cx": (cx - x) * s, "cy": (cy - y) * s}


def crop_image(img: np.ndarray, crop: tuple[float, float, float], size: int) -> np.ndarray:
    """Resample the square (x, y, side) of ``img`` to size x size; outside the image is 0.

    Uses the continuous mapping u' = (u - x) * size / side (pixel i spans [i, i + 1)). When shrinking, the
    image is first area-downsampled to about the target scale so the bilinear warp does not alias.
    """
    x, y, side = crop
    s = size / side
    src, ax, ay = img, 1.0, 1.0
    if s < 1:
        h, w = img.shape[:2]
        w2, h2 = max(1, round(w * s)), max(1, round(h * s))
        src = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA)
        ax, ay = w2 / w, h2 / h
    # Edge coordinates u' = (s / ax) u2 - s x; warpAffine works in pixel-centre coordinates (u = p + 0.5).
    kx, ky = s / ax, s / ay
    m = np.array([[kx, 0, 0.5 * kx - s * x - 0.5], [0, ky, 0.5 * ky - s * y - 0.5]])
    return cv2.warpAffine(src, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


EVAL_ERODE = 0.02  # the evaluation face region is shrunk by this fraction of the crop size


def face_region(landmarks_crop: np.ndarray, size: int) -> np.ndarray:
    """(size, size) uint8 mask, 255 inside the face: the convex hull of the face-mesh landmarks (crop pixels),
    eroded slightly so the boundary of the hull itself isn't scored.

    It comes from landmarks, not from the capture's own segmentation, so it is the same kind of region whatever
    the masks look like: every capture setting is scored on the face's interior.
    """
    m = np.zeros((size, size), np.uint8)
    hull = cv2.convexHull(np.round(np.asarray(landmarks_crop, np.float64) * 16).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 255, lineType=cv2.LINE_8, shift=4)
    r = max(1, round(EVAL_ERODE * size))
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


# --- camera conventions -------------------------------------------------------------------------------------


def opengl_c2w(R_wc, t_wc) -> np.ndarray:
    """4x4 OpenGL camera-to-world matrix (nerfstudio) from an OpenCV world-to-camera rotation and translation."""
    R = np.asarray(R_wc, np.float64).reshape(3, 3)
    t = np.asarray(t_wc, np.float64)
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t
    return c2w @ GL_FROM_CV


def qvec(R) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation matrix, w >= 0 (COLMAP's convention)."""
    R = np.asarray(R, np.float64).reshape(3, 3)
    # Bar-Itzhack (2000): the quaternion is the top eigenvector of this symmetric 4x4 matrix (lower triangle
    # given; eigh reads only that), which also makes it robust to a slightly non-orthonormal R.
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]],
    ]) / 3.0
    vals, vecs = np.linalg.eigh(K, UPLO="L")
    x, y, z, w = vecs[:, np.argmax(vals)]
    q = np.array([w, x, y, z])
    return q if q[0] >= 0 else -q


# --- inputs ---------------------------------------------------------------------------------------------------


def _cameras(ctx: Context) -> tuple[list[dict], dict]:
    """(frames [{"index", "R_wc", "t_wc"}], camera {"model", "width", "height", "fx", "fy", "cx", "cy", "k1"})
    in full-frame pixels: from track.json (ok frames) + intrinsics.json in avatar mode, or from cameras.json
    in scene mode (its "camera" entry is written by the cameras stage next to the artifacts.py fields)."""
    if ctx.cfg["mode"] == "scene":
        cams = read_json(ctx.work / "cameras" / "cameras.json")
        return cams["frames"], cams["camera"]
    track = read_json(ctx.work / "track" / "track.json")
    intr = read_json(ctx.work / "intrinsics" / "intrinsics.json")
    camera = {"model": "PINHOLE", **{k: intr[k] for k in ("width", "height", "fx", "fy", "cx", "cy")}, "k1": 0.0}
    return [f for f in track["frames"] if f["ok"]], camera


def _alpha_dir(ctx: Context) -> Path | None:
    try:
        return alpha_dir(ctx.work)
    except FileNotFoundError:
        return None


def _holdout(ctx: Context) -> set[int]:
    """Indices of the frames ingest held out for evaluation."""
    return {f["index"] for f in frames_index(ctx.work)["frames"] if f.get("holdout")}


def _manifest(ctx: Context) -> Path:
    return ctx.work / "export-written.json"


def _clean(ctx: Context) -> None:
    """Remove the files the previous export recorded in its manifest, and the folders that leaves empty."""
    if not _manifest(ctx).exists():
        return
    out = ctx.out.resolve()
    for rel in json.loads(_manifest(ctx).read_text()):
        p = (out / rel).resolve()
        if out not in p.parents:  # a manifest entry outside <out> is not ours to delete
            continue
        p.unlink(missing_ok=True)
        for d in p.parents:
            if d == out or not d.is_dir() or any(d.iterdir()):
                break
            d.rmdir()
    _manifest(ctx).unlink()


# --- writers ----------------------------------------------------------------------------------------------------


def write_likeness_splat(ctx: Context, written: list[str]) -> int:
    """likeness-splat dataset into ctx.out; returns the number of frames written. Each written path (relative
    to ctx.out) is appended to ``written``, here and in the other writers."""
    track = read_json(ctx.work / "track" / "track.json")
    intr = read_json(ctx.work / "intrinsics" / "intrinsics.json")
    alphas = _alpha_dir(ctx)
    if alphas is None:
        raise FileNotFoundError("likeness-splat export needs an alpha matte: run segment (and matte) first")
    index = {f["index"]: f for f in frames_index(ctx.work)["frames"]}
    files = {i: f["file"] for i, f in index.items()}
    # With held-out frames (ingest "holdout") they are the test split; otherwise every test_every-th frame.
    by_holdout = any(f.get("holdout") for f in index.values())
    size, every = int(ctx.cfg["size"]), int(ctx.cfg["test_every"])
    W, H = int(frames_index(ctx.work)["width"]), int(frames_index(ctx.work)["height"])
    frames, evals = [], []
    for tf in track["frames"]:
        if not tf["ok"]:
            continue
        crop = face_crop(tf["landmarks2d"]) if ctx.cfg.get("crop", "face") == "face" else full_crop(W, H)
        rgb = read_rgb(ctx.work / "ingest" / "frames" / files[tf["index"]])
        alpha = read_gray(alphas / frame_name(tf["index"]))
        rgba = crop_image(np.dstack([rgb, alpha]), crop, size)
        i = len(frames)
        file = frame_name(i)
        write_image(ctx.out / file, rgba)
        written.append(file)
        frames.append({
            "file": file,
            "R_wc": [float(v) for v in tf["R_wc"]],
            "t_wc": [float(v) for v in tf["t_wc"]],
            **crop_intrinsics(intr["fx"], intr["fy"], intr["cx"], intr["cy"], crop, size),
            "weights": [round(float(w), 5) for w in tf["weights"]],
            "split": ("test" if index[tf["index"]].get("holdout") else "train") if by_holdout
            else ("test" if every > 0 and i % every == every - 1 else "train"),
            "source_index": index[tf["index"]].get("source_index"),
        })
        if by_holdout and frames[-1]["split"] == "test":
            x, y, side = crop
            lm = (np.asarray(tf["landmarks2d"], np.float64) - [x, y]) * (size / side)
            write_image(ctx.out / "eval" / file, face_region(lm, size))
            written.append(f"eval/{file}")
            evals.append({"file": file, "face": f"eval/{file}", "source_index": frames[-1]["source_index"]})
    if not frames:
        raise ValueError("no tracked frames to export (every track frame has ok = false)")
    write_json(ctx.out / "frames.json", {
        "version": 1, "source": "tracked", "width": size, "height": size,
        "expressionNames": list(track["expression_names"]), "identity": [float(v) for v in track["identity"]],
        "frames": frames,
    })
    written.append("frames.json")
    if evals:
        write_json(ctx.out / "eval" / "eval.json", {
            "region": "face", "note": "convex hull of the face-mesh landmarks, eroded; see stages/export.face_region",
            "frames": evals})
        written.append("eval/eval.json")
    return len(frames)


def _write_images(ctx: Context, indices: list[int], written: list[str]) -> bool:
    """Full frames into <out>/images/ (RGBA when an alpha exists, plus binary masks/), once per export (nerfstudio
    and colmap share them). Returns has-alpha."""
    files = {f["index"]: f["file"] for f in frames_index(ctx.work)["frames"]}
    alphas = _alpha_dir(ctx)
    for i in indices:
        name = frame_name(i)
        if f"images/{name}" in written:
            continue
        rgb = read_rgb(ctx.work / "ingest" / "frames" / files[i])
        if alphas is None:
            write_image(ctx.out / "images" / name, rgb)
            written.append(f"images/{name}")
            continue
        alpha = read_gray(alphas / name)
        write_image(ctx.out / "images" / name, np.dstack([rgb, alpha]))
        write_image(ctx.out / "masks" / name, np.where(alpha >= 128, 255, 0).astype(np.uint8))
        written += [f"images/{name}", f"masks/{name}"]
    return alphas is not None


DEPTH_MAX = 65535  # 16-bit depth PNG code of a frame's largest depth


def write_depth_png(path: Path, depth: np.ndarray) -> float:
    """Depth (H, W) as a 16-bit PNG of round(depth / scale); returns scale (depth = png * scale)."""
    d = np.nan_to_num(np.asarray(depth, np.float64), nan=0.0, posinf=0.0, neginf=0.0).clip(0, None)
    scale = float(d.max()) / DEPTH_MAX or 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.round(d / scale).astype(np.uint16))
    return scale


def write_nerfstudio(ctx: Context, written: list[str]) -> int:
    frames, cam = _cameras(ctx)
    indices = [f["index"] for f in frames]
    has_alpha = _write_images(ctx, indices, written)
    depth_src = ctx.work / "priors" / "depth"
    has_depth = depth_src.is_dir() and all(load_array(depth_src, Path(frame_name(i)).stem) is not None for i in indices)
    out_frames = []
    for f in frames:
        name = frame_name(f["index"])
        entry = {"file_path": f"images/{name}", "transform_matrix": opengl_c2w(f["R_wc"], f["t_wc"]).tolist()}
        if has_alpha:
            entry["mask_path"] = f"masks/{name}"
        if has_depth:
            depth = load_array(depth_src, Path(frame_name(f["index"])).stem)
            entry["depth_scale"] = write_depth_png(ctx.out / "depth" / name, depth)
            entry["depth_file_path"] = f"depth/{name}"
            written.append(f"depth/{name}")
        out_frames.append(entry)
    meta = {
        "camera_model": "OPENCV",
        "fl_x": cam["fx"], "fl_y": cam["fy"], "cx": cam["cx"], "cy": cam["cy"], "w": cam["width"], "h": cam["height"],
        "k1": cam.get("k1", 0.0), "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "world": "ict-model-space" if ctx.cfg["mode"] == "avatar" else "colmap-sfm",
        "frames": out_frames,
    }
    if has_depth:
        meta["depth_kind"] = "relative_inverse"
    held = _holdout(ctx)
    if held & set(indices):
        test = [e["file_path"] for e, i in zip(out_frames, indices) if i in held]
        meta["train_filenames"] = [e["file_path"] for e, i in zip(out_frames, indices) if i not in held]
        meta["val_filenames"] = meta["test_filenames"] = test
    write_json(ctx.out / "transforms.json", meta)
    written.append("transforms.json")
    return len(out_frames)


def write_colmap(ctx: Context, written: list[str]) -> int:
    if ctx.cfg["mode"] != "scene":
        raise ValueError("the colmap export needs scene mode (cameras and points from SfM)")
    cams = read_json(ctx.work / "cameras" / "cameras.json")
    frames, cam = cams["frames"], cams["camera"]
    _write_images(ctx, [f["index"] for f in frames], written)
    sparse = ctx.out / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    if cam["model"] == "SIMPLE_RADIAL":
        params = [cam["fx"], cam["cx"], cam["cy"], cam.get("k1", 0.0)]
    else:
        params = [cam["fx"], cam["fy"], cam["cx"], cam["cy"]]
    (sparse / "cameras.txt").write_text(
        "# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n"
        f"1 {cam['model']} {cam['width']} {cam['height']} {' '.join(f'{p:.10g}' for p in params)}\n")
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME", "# POINTS2D[] as (X, Y, POINT3D_ID)"]
    for f in frames:
        q, t = qvec(f["R_wc"]), f["t_wc"]
        lines += [f"{f['index'] + 1} {' '.join(f'{v:.12g}' for v in (*q, *t))} 1 {frame_name(f['index'])}", ""]
    (sparse / "images.txt").write_text("\n".join(lines) + "\n")
    pts = np.load(ctx.work / "cameras" / cams["points"])
    rows = ["# POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)"]
    for k, p in enumerate(pts):
        r, g, b = (int(round(c)) for c in p[3:6])
        rows.append(f"{k + 1} {p[0]:.9g} {p[1]:.9g} {p[2]:.9g} {r} {g} {b} 0")
    (sparse / "points3D.txt").write_text("\n".join(rows) + "\n")
    written += [f"sparse/0/{n}" for n in ("cameras.txt", "images.txt", "points3D.txt")]
    held = _holdout(ctx)
    test = [frame_name(f["index"]) for f in frames if f["index"] in held]
    if test:
        (sparse / "test.txt").write_text("\n".join(test) + "\n")
        written.append("sparse/0/test.txt")
    return len(frames)


WRITERS = {"likeness-splat": write_likeness_splat, "nerfstudio": write_nerfstudio, "colmap": write_colmap}


@stage("export", config=("formats", "size", "test_every", "mode", "crop"),
       depends=("ingest", "intrinsics", "track", "segment", "matte", "smooth", "priors", "cameras"))
def run(ctx: Context) -> dict:
    unknown = set(ctx.cfg["formats"]) - set(WRITERS)
    if unknown:
        raise ValueError(f"unknown export formats {sorted(unknown)}; known: {sorted(WRITERS)}")
    if "likeness-splat" in ctx.cfg["formats"] and ctx.cfg["mode"] != "avatar":
        raise ValueError("the likeness-splat export needs avatar mode (a tracked face)")
    ctx.out.mkdir(parents=True, exist_ok=True)
    _clean(ctx)
    written: list[str] = []
    try:
        return {fmt: WRITERS[fmt](ctx, written) for fmt in ctx.cfg["formats"]}
    finally:  # also after a failure, so the next export removes what this one got to write
        write_json(_manifest(ctx), sorted(set(written)))
