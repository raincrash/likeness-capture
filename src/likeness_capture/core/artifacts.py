"""The files each stage writes, and helpers to read them. This is the contract between stages.

All frame files are named by the frame's index in the *selected* sequence: 000000.png, 000001.png, ...

ingest/      frames/NNNNNN.png    RGB uint8, source resolution capped at cfg["max_side"]
             frames.json          {"fps", "width", "height", "source_frames", "source_kind": "video"|"images",
                                   "frames": [{"index", "file", "source_index", "time", "sharpness"}]}
intrinsics/  intrinsics.json      {"fx", "fy", "cx", "cy", "width", "height", "hfov_deg", "method"}
segment/     masks/NNNNNN.png     L uint8, 0 or 255 (subject)
matte/       alpha/NNNNNN.png     L uint8 alpha, 0..255
smooth/      alpha/NNNNNN.png     L uint8 alpha, temporally stabilised
track/       track.json           avatar path only:
                                  {"identity": [I floats], "expression_names": [E names, ICT order],
                                   "frames": [{"index", "ok", "R_wc": 9 floats row-major, "t_wc": 3 floats (m),
                                               "weights": E floats, "landmarks2d": [[x, y] * 478] (px)}]}
                                  Cameras map ICT model space (m, y up, face +z) to OpenCV camera space.
priors/      depth/NNNNNN.npz     float16 (H, W) relative inverse depth (larger = nearer); in avatar mode computed
                                  on the head crop (core.roi) and 0 (unknown) outside it
             normals/NNNNNN.npz   float16 (H, W, 3) camera-space unit normals, OpenCV axes; zero vectors where
                                  unknown
cameras/     cameras.json         scene path only: {"camera": {"model", "width", "height", "fx", "fy", "cx", "cy", "k1"},
                                   "registered", "total", "frames": [{"index", "R_wc", "t_wc"}], "points": "points.npy"}
             points.npy           (P, 6) float32: xyz, rgb 0..255
export/      (writes into <out>/ directly; see likeness_capture.stages.export)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def frame_name(i: int, ext: str = "png") -> str:
    return f"{i:06d}.{ext}"


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=_np_default))


def _np_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def read_rgb(path: Path) -> np.ndarray:
    """(H, W, 3) uint8."""
    return np.asarray(Image.open(path).convert("RGB"))


def read_gray(path: Path) -> np.ndarray:
    """(H, W) uint8."""
    return np.asarray(Image.open(path).convert("L"))


def write_image(path: Path, arr: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(arr)).save(path, compress_level=1)


def frames_index(work: Path) -> dict:
    return read_json(work / "ingest" / "frames.json")


def alpha_dir(work: Path) -> Path:
    """The best available alpha: smoothed, else raw matte, else the binary mask."""
    for d in (work / "smooth" / "alpha", work / "matte" / "alpha", work / "segment" / "masks"):
        if d.is_dir() and any(d.iterdir()):
            return d
    raise FileNotFoundError("no alpha: run segment (and matte) first")


def save_array(path: Path, arr: np.ndarray) -> None:
    """Write ``path`` (.npz, compressed; key ``a``). Priors are mostly zeros outside the head crop, so this is
    several times smaller than .npy."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(path).with_suffix(".npz"), a=arr)


def load_array(folder: Path, stem: str) -> np.ndarray | None:
    """``folder/stem.npz`` (or a plain ``.npy``), or None if neither exists."""
    z, n = Path(folder) / f"{stem}.npz", Path(folder) / f"{stem}.npy"
    if z.exists():
        with np.load(z) as f:
            return f["a"]
    return np.load(n) if n.exists() else None
