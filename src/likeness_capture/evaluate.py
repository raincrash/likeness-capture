"""Held-out face scoring, shared by the capture (which writes the held-out frames and face regions) and the
likeness-splat trainer (which renders them and calls this).

A capture's test split is a fixed set of source frames (ingest ``holdout``) with a guard window training can't
use. Each held-out frame is scored inside its face region (``<dataset>/eval/*.png``: the eroded convex hull of
the face-mesh landmarks, written by the export stage). The region comes from landmarks, not from the capture's
masks, so different capture settings are compared on the same frames and the same kind of region: a tighter or
looser mask can't change the score.

What the score covers: segmentation, matting, tracking and camera quality as they affect how well the trained
avatar reproduces unseen frames of the face. It does not score hair and silhouette edges directly.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .core.artifacts import read_gray, read_json


def psnr(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """PSNR (dB) over the masked pixels; images float in 0..1, (H, W, 3); mask (H, W) bool."""
    mse = float(((pred - gt) ** 2)[mask].mean())
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim_map(pred: np.ndarray, gt: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Per-pixel SSIM (Wang et al. 2004, Gaussian window, sigma 1.5), averaged over channels: (H, W)."""
    c1, c2 = 0.01**2, 0.03**2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), sigma, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    mu_x, mu_y = blur(pred), blur(gt)
    sxx = blur(pred * pred) - mu_x**2
    syy = blur(gt * gt) - mu_y**2
    sxy = blur(pred * gt) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return s.mean(-1)


def face_regions(dataset: Path) -> dict[str, tuple[np.ndarray, int]]:
    """Held-out frame file -> (face region (H, W) bool, source frame index). Empty if the capture has none."""
    path = Path(dataset) / "eval" / "eval.json"
    if not path.exists():
        return {}
    return {e["file"]: (read_gray(Path(dataset) / e["face"]) > 0, e["source_index"])
            for e in read_json(path)["frames"]}


def face_scores(pred: np.ndarray, gt: np.ndarray, face: np.ndarray) -> dict:
    """PSNR and SSIM of one held-out frame inside its face region. pred, gt: (H, W, 3) float 0..1."""
    pred, gt = np.asarray(pred, np.float32), np.asarray(gt, np.float32)
    return {"psnr": psnr(pred, gt, face), "ssim": float(ssim_map(pred, gt)[face].mean()), "face_px": int(face.sum())}


def summarize(rows: list[dict], train_frames: int) -> dict:
    """Per-frame scores (each with ``source_index``) -> the summary a training run stores in metrics.json."""
    return {
        "frames": len(rows),
        "train_frames": train_frames,
        "face_psnr": float(np.mean([r["psnr"] for r in rows])) if rows else None,
        "face_ssim": float(np.mean([r["ssim"] for r in rows])) if rows else None,
        "face_lpips": float(np.mean([r["lpips"] for r in rows])) if rows and all("lpips" in r for r in rows) else None,
        "source_indices": [r["source_index"] for r in rows],
        "per_frame": rows,
    }


def table(results: dict[str, dict]) -> str:
    """Markdown table comparing several runs' summaries, on the held-out source frames they all scored.

    Captures of the same source pick the same held-out frames, but a frame the tracker failed on in one capture
    is missing from its test split, so means are taken over the common frames only.
    """
    common = set.intersection(*(set(r["source_indices"]) for r in results.values()))
    with_lpips = all(all("lpips" in f for f in r["per_frame"]) for r in results.values())
    lines = [f"Held-out source frames scored by every run: {len(common)}", "",
             "| run | train frames | face PSNR ↑ | face SSIM ↑ |" + (" face LPIPS ↓ |" if with_lpips else ""),
             "|---|---|---|---|" + ("---|" if with_lpips else "")]
    for name, r in results.items():
        rows = [f for f in r["per_frame"] if f["source_index"] in common]
        p = np.mean([f["psnr"] for f in rows]) if rows else float("nan")
        q = np.mean([f["ssim"] for f in rows]) if rows else float("nan")
        line = f"| {name} | {r['train_frames']} | {p:.2f} dB | {q:.4f} |"
        if with_lpips:
            line += f" {np.mean([f['lpips'] for f in rows]):.4f} |" if rows else " nan |"
        lines.append(line)
    return "\n".join(lines)
