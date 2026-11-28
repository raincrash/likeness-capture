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

import numpy as np
import torch
from likeness_metrics import appearance, paired_bootstrap
from likeness_metrics import summarize as bootstrap_summary

from .core.artifacts import read_gray, read_json

# Scores of an exact copy are capped here so means over frames stay finite (likeness-metrics' protocol cap).
MAX_DB = 100.0


def face_regions(dataset: Path) -> dict[str, tuple[np.ndarray, int]]:
    """Held-out frame file -> (face region (H, W) bool, source frame index). Empty if the capture has none."""
    path = Path(dataset) / "eval" / "eval.json"
    if not path.exists():
        return {}
    return {e["file"]: (read_gray(Path(dataset) / e["face"]) > 0, e["source_index"])
            for e in read_json(path)["frames"]}


def face_scores(pred, gt, face: np.ndarray, lpips: str | None = None) -> dict:
    """Scores of one held-out frame inside its face region, computed by likeness-metrics.

    pred, gt: (H, W, 3) in 0..1 (numpy or torch, on any device); face: (H, W) bool. PSNR and SSIM are over the
    face pixels (SSIM's window still sees the pixels around them). With ``lpips`` (``"vgg"`` or ``"alex"``),
    LPIPS is scored on the face's bounding box with everything outside the face set to black in both images.
    """
    pred, gt = torch.as_tensor(pred, dtype=torch.float32), torch.as_tensor(gt, dtype=torch.float32)
    gt = gt.to(pred.device)
    mask = torch.as_tensor(np.asarray(face, bool), device=pred.device)
    row = {"psnr": appearance.psnr(pred, gt, mask, max_db=MAX_DB).item(),
           "ssim": appearance.ssim(pred, gt, mask).item(), "face_px": int(mask.sum())}
    if lpips is not None and mask.any():
        ys, xs = torch.nonzero(mask, as_tuple=True)
        box = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
        m = mask[..., None].to(pred.dtype)
        row["lpips"] = appearance.lpips((pred * m)[box], (gt * m)[box], net=lpips).item()
    return row


def _ci(values: list[float]) -> list[float] | None:
    return list(bootstrap_summary(values).ci) if values else None


def summarize(rows: list[dict], train_frames: int) -> dict:
    """Per-frame scores (each with ``source_index``) -> the summary a training run stores in metrics.json.

    Means come with 95% bootstrap intervals over the frames (``*_ci``), from likeness-metrics.
    """
    psnr, ssim = [r["psnr"] for r in rows], [r["ssim"] for r in rows]
    lpips = [r["lpips"] for r in rows] if rows and all("lpips" in r for r in rows) else []
    return {
        "frames": len(rows),
        "train_frames": train_frames,
        "face_psnr": float(np.mean(psnr)) if rows else None,
        "face_psnr_ci": _ci(psnr),
        "face_ssim": float(np.mean(ssim)) if rows else None,
        "face_ssim_ci": _ci(ssim),
        "face_lpips": float(np.mean(lpips)) if lpips else None,
        "face_lpips_ci": _ci(lpips),
        "source_indices": [r["source_index"] for r in rows],
        "per_frame": rows,
    }


def table(results: dict[str, dict]) -> str:
    """Markdown table comparing several runs' summaries, on the held-out source frames they all scored.

    Captures of the same source pick the same held-out frames, but a frame the tracker failed on in one capture
    is missing from its test split, so means are taken over the common frames only. The last column is each
    run's face PSNR minus the first run's on those frames, with a paired-bootstrap 95% interval and p-value.
    """
    common = sorted(set.intersection(*(set(r["source_indices"]) for r in results.values())))
    with_lpips = all(all("lpips" in f for f in r["per_frame"]) for r in results.values())

    def aligned(r: dict, key: str) -> list[float]:
        by_source = {f["source_index"]: f[key] for f in r["per_frame"]}
        return [by_source[s] for s in common]

    lines = [f"Held-out source frames scored by every run: {len(common)}", "",
             "| run | train frames | face PSNR ↑ | face SSIM ↑ |" + (" face LPIPS ↓ |" if with_lpips else "")
             + " Δ face PSNR vs first (95% CI, p) |",
             "|---|---|---|---|" + ("---|" if with_lpips else "") + "---|"]
    base = None
    for name, r in results.items():
        p = aligned(r, "psnr")
        line = (f"| {name} | {r['train_frames']} | {np.mean(p) if p else float('nan'):.2f} dB "
                f"| {np.mean(aligned(r, 'ssim')) if p else float('nan'):.4f} |")
        if with_lpips:
            line += f" {np.mean(aligned(r, 'lpips')):.4f} |" if p else " nan |"
        if base is None:
            base = p
            line += " (reference) |"
        elif len(p) >= 2:
            c = paired_bootstrap(p, base)
            p_txt = "< 0.001" if c.p_value < 0.001 else f"{c.p_value:.3f}"
            line += f" {c.delta:+.2f} dB ({c.ci[0]:+.2f} to {c.ci[1]:+.2f}, p {p_txt}) |"
        else:
            line += " – |"
        lines.append(line)
    return "\n".join(lines)
