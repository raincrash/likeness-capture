"""cameras (scene mode): structure from motion with pycolmap -> ``cameras/cameras.json`` + ``cameras/points.npy``.

SIFT features on the ingest frames, sequential matching (each frame against its next ``OVERLAP`` frames, which
suits video), and COLMAP's incremental mapper with one camera shared by every frame (SIMPLE_RADIAL: f, cx, cy,
k1). The camera is initialised from ``intrinsics/intrinsics.json`` when it exists, and its focal length is held
fixed when those intrinsics came from a known field of view (method "fixed"). When ``segment/masks`` exist,
features are only extracted on the (slightly dilated) subject, so that a subject turning in front of a static
background, or people walking by, does not confuse the mapper.

Outputs (artifacts.py, plus a "camera" entry the export stage reads):

    cameras.json  {"frames": [{"index", "R_wc", "t_wc"}],        registered frames only, OpenCV world-to-camera
                   "points": "points.npy",
                   "camera": {"model", "width", "height", "fx", "fy", "cx", "cy", "k1"},
                   "registered": n, "total": N}
    points.npy    (P, 6) float32: x, y, z (SfM world units), r, g, b (0..255)

If several models are reconstructed the largest is kept; fewer than half the frames registered is an error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:  # imported lazily: pycolmap and torch each bundle libomp, and loading both aborts
    import pycolmap

from ..core.artifacts import frame_name, frames_index, read_gray, read_json, write_image, write_json
from ..core.licenses import ModelCard
from ..core.pipeline import Context, stage

COLMAP = ModelCard("colmap", "BSD-3-Clause", "https://github.com/colmap/colmap")
OVERLAP = 10  # sequential matching window (frames)
MASK_DILATE_PX = 15  # grow the subject mask so features on its silhouette survive
MIN_REGISTERED = 0.5  # fraction of frames that must be registered


def camera_entry(cam: pycolmap.Camera) -> dict:
    """The shared camera as a plain dict (pixels, continuous coordinates as COLMAP uses them)."""
    p = list(cam.params)
    name = cam.model.name
    if name == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p
        fx = fy = f
    elif name == "SIMPLE_PINHOLE":
        (f, cx, cy), k1 = p, 0.0
        fx = fy = f
    elif name == "PINHOLE":
        (fx, fy, cx, cy), k1 = p, 0.0
    else:
        raise ValueError(f"unexpected camera model {name}")
    return {"model": "SIMPLE_RADIAL" if name == "SIMPLE_RADIAL" else "PINHOLE", "width": cam.width,
            "height": cam.height, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "k1": k1}


def reconstruction_to_artifacts(rec: pycolmap.Reconstruction) -> tuple[list[dict], dict, np.ndarray]:
    """(frames, camera, points) of a reconstruction whose images are named NNNNNN.png."""
    frames = []
    for img in rec.images.values():
        if not img.has_pose:
            continue
        pose = img.cam_from_world()
        frames.append({"index": int(img.name.split(".")[0]), "R_wc": pose.rotation.matrix().ravel().tolist(),
                       "t_wc": np.asarray(pose.translation).tolist()})
    frames.sort(key=lambda f: f["index"])
    cam = camera_entry(next(iter(rec.cameras.values())))
    pts = [np.concatenate([p.xyz, p.color]) for p in rec.points3D.values()]
    points = np.asarray(pts, np.float32).reshape(-1, 6)
    return frames, cam, points


@stage("cameras", depends=("ingest", "intrinsics", "segment"), enabled=lambda cfg: cfg["mode"] == "scene")
def run(ctx: Context) -> dict:
    import pycolmap

    ctx.licenses.use(COLMAP)
    work = ctx.dir("cameras")
    meta = frames_index(ctx.work)
    image_dir = ctx.work / "ingest" / "frames"
    names = [f["file"] for f in meta["frames"]]

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    intr_path = ctx.work / "intrinsics" / "intrinsics.json"
    intr = read_json(intr_path) if intr_path.exists() else None
    if intr:
        reader.camera_params = f"{(intr['fx'] + intr['fy']) / 2},{intr['cx']},{intr['cy']},0"
    seg = ctx.work / "segment" / "masks"
    if seg.is_dir() and any(seg.iterdir()):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MASK_DILATE_PX + 1,) * 2)
        for f in meta["frames"]:
            m = cv2.dilate(read_gray(seg / frame_name(f["index"])), kernel)
            write_image(work / "masks" / f"{f['file']}.png", m)  # COLMAP looks for <image name>.png
        reader.mask_path = str(work / "masks")

    db = work / "database.db"
    pycolmap.extract_features(db, image_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader)
    pycolmap.match_sequential(db, pairing_options=pycolmap.SequentialPairingOptions(overlap=OVERLAP))
    opts = pycolmap.IncrementalPipelineOptions()
    if intr and intr.get("method") == "fixed":
        opts.ba_refine_focal_length = False
        opts.mapper.abs_pose_refine_focal_length = False
    recs = pycolmap.incremental_mapping(db, image_dir, work / "sparse", opts)
    if not recs:
        raise RuntimeError("COLMAP could not reconstruct the scene (no initial pair found): the video may lack "
                           "parallax or texture")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    frames, cam, points = reconstruction_to_artifacts(rec)
    if len(frames) < MIN_REGISTERED * len(names):
        raise RuntimeError(f"COLMAP registered only {len(frames)} of {len(names)} frames (< {MIN_REGISTERED:.0%}): "
                           "try more overlap between frames (lower --stride), more texture or slower motion")
    np.save(work / "points.npy", points)
    write_json(work / "cameras.json", {"frames": frames, "points": "points.npy", "camera": cam,
                                       "registered": len(frames), "total": len(names)})
    return {"registered": len(frames), "total": len(names), "points": len(points), "models": len(recs),
            "camera": cam["model"], "fx": round(cam["fx"], 2)}
