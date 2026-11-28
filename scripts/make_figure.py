"""README figure: what a capture produces, for a few frames of an avatar capture.

Columns: input (face crop) | alpha matte | tracked ICT mesh | depth | normals. With ``--wide``: one full frame
with the head crop the neural stages work on (box) and everything outside the alpha dimmed.

    uv run python scripts/make_figure.py data/me docs/images/stages.jpg --frames 3
    uv run python scripts/make_figure.py data/me docs/images/wide.jpg --wide
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from likeness_capture.core.artifacts import alpha_dir, frame_name, read_gray, read_json, read_rgb
from likeness_capture.ict.model import load_ict
from likeness_capture.stages.export import crop_image, face_crop

TILE = 320
PARTS = ("face", "head_neck")


def _inferno(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x[valid], [2, 98]) if valid.any() else (0.0, 1.0)
    u = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = cv2.applyColorMap((u * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    return np.where(valid[..., None], rgb, 18).astype(np.uint8)


def _mesh(rgb: np.ndarray, verts: np.ndarray, tris: np.ndarray, R: np.ndarray, t: np.ndarray,
          k: dict) -> np.ndarray:
    """Front-facing triangle edges of the posed mesh, drawn over a dimmed frame (full-frame pixels)."""
    cam = verts @ R.T + t
    uv = np.stack([k["fx"] * cam[:, 0] / cam[:, 2] + k["cx"], k["fy"] * cam[:, 1] / cam[:, 2] + k["cy"]], 1)
    a, b, c = cam[tris[:, 0]], cam[tris[:, 1]], cam[tris[:, 2]]
    facing = (np.cross(b - a, c - a) * a).sum(1) < 0  # normal towards the camera (OpenCV: camera at origin)
    layer = np.zeros_like(rgb)
    lines = np.round(uv[tris[facing][::2]] * 4).astype(np.int32)  # every other triangle: readable wireframe
    cv2.polylines(layer, list(lines), True, (120, 220, 255), 1, cv2.LINE_AA, shift=2)
    w = layer.max(-1, keepdims=True) / 255.0 * 0.8
    return (rgb * 0.6 * (1 - w) + layer * w).astype(np.uint8)


def wide(work: Path, frame: dict, width: int = 1600, keep: float = 0.7) -> np.ndarray:
    """The frame (central ``keep`` of its width): outside the alpha dimmed, the head crop (core.roi) outlined."""
    from likeness_capture.core.roi import head_roi

    name = frame_name(frame["index"])
    rgb = read_rgb(work / "ingest" / "frames" / name).astype(np.float32)
    alpha = read_gray(alpha_dir(work) / name)[..., None] / 255.0
    out = rgb * (0.3 + 0.7 * alpha)
    meta = read_json(work / "ingest" / "frames.json")
    roi = head_roi(read_json(work / "track" / "track.json"), int(meta["width"]), int(meta["height"]))
    s = width / rgb.shape[1]
    out = cv2.resize(out.clip(0, 255).astype(np.uint8), (width, round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
    if roi is not None:
        x0, y0, x1, y1 = (round(v * s) for v in roi)
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (120, 220, 255), 2, cv2.LINE_AA)
    a = round(width * (1 - keep) / 2)
    return out[:, a: width - a]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", type=Path, help="likeness-capture output folder (avatar mode)")
    ap.add_argument("dest", type=Path)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--wide", action="store_true", help="one full frame with the head crop outlined")
    a = ap.parse_args()
    work = a.capture / ".work"
    track = read_json(work / "track" / "track.json")
    k = read_json(work / "intrinsics" / "intrinsics.json")
    ok = [f for f in track["frames"] if f["ok"]]
    # Spread over the clip, preferring varied head poses: pick by yaw quantiles.
    yaw = np.array([np.arctan2(f["R_wc"][2], f["R_wc"][8]) for f in ok])
    picks = [ok[int(i)] for i in np.argsort(yaw)[np.linspace(len(ok) * 0.1, len(ok) * 0.9, a.frames).astype(int)]]
    if a.wide:
        img = wide(work, picks[len(picks) // 2])
        a.dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.dest), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"wrote {a.dest}")
        return
    ict = load_ict()
    tris = np.concatenate([ict.tris[slice(*ict.parts[p]["tris"])] for p in PARTS])
    identity = np.asarray(track["identity"])
    alphas = alpha_dir(work)
    rows = []
    for f in picks:
        name = frame_name(f["index"])
        rgb = read_rgb(work / "ingest" / "frames" / name)
        alpha = read_gray(alphas / name)
        crop = face_crop(np.asarray(f["landmarks2d"]))
        R = np.asarray(f["R_wc"]).reshape(3, 3)
        verts = ict.evaluate(np.asarray(f["weights"]), identity)
        mesh = _mesh(rgb, verts, tris, R, np.asarray(f["t_wc"]), k)
        tiles = [crop_image(rgb, crop, TILE)]
        al = crop_image(alpha, crop, TILE)[..., None] / 255.0
        yy, xx = np.indices((TILE, TILE)) // 16
        checker = (((yy + xx) % 2) * 40 + 150)[..., None]
        tiles.append((tiles[0] * al + checker * (1 - al)).astype(np.uint8))
        tiles.append(crop_image(mesh, crop, TILE))
        depth_path = work / "priors" / "depth" / f"{name[:-4]}.npy"
        if depth_path.exists():
            d = crop_image(np.load(depth_path).astype(np.float32), crop, TILE)
            n = crop_image(np.load(work / "priors" / "normals" / f"{name[:-4]}.npy").astype(np.float32), crop, TILE)
            valid = (al[..., 0] > 0.5) & (d > 0)
            tiles.append(_inferno(d, valid))
            nrm = ((n * [1, -1, -1] + 1) * 127.5).clip(0, 255).astype(np.uint8)  # OpenCV -> view-space colours
            tiles.append(np.where(valid[..., None], nrm, 18).astype(np.uint8))
        rows.append(np.concatenate(tiles, 1))
    grid = np.concatenate(rows, 0)
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.dest), grid[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {a.dest} ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
