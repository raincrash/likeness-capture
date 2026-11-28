"""Held-out face scoring (likeness_capture.evaluate)."""

from __future__ import annotations

import numpy as np
import pytest

from likeness_capture import evaluate
from likeness_capture.core.artifacts import write_image, write_json


def test_face_scores_only_look_inside_the_mask():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0, 1, (64, 64, 3)).astype(np.float32)
    pred = gt.copy()
    pred[:, 32:] = 0  # wrong outside the mask
    mask = np.zeros((64, 64), bool)
    mask[8:56, 4:24] = True
    exact = evaluate.face_scores(pred, gt, mask)
    assert exact["psnr"] == evaluate.MAX_DB and exact["ssim"] == pytest.approx(1.0, abs=1e-5)
    assert exact["face_px"] == mask.sum() and "lpips" not in exact
    noisy = np.clip(gt + rng.normal(0, 0.1, gt.shape), 0, 1).astype(np.float32)
    assert evaluate.face_scores(noisy, gt, mask)["psnr"] == pytest.approx(20.0, abs=0.6)


def test_face_scores_match_likeness_metrics():
    import torch
    from likeness_metrics import appearance

    rng = np.random.default_rng(1)
    gt = rng.uniform(0, 1, (48, 40, 3)).astype(np.float32)
    pred = np.clip(gt + rng.normal(0, 0.05, gt.shape), 0, 1).astype(np.float32)
    mask = np.zeros((48, 40), bool)
    mask[10:40, 5:30] = True
    row = evaluate.face_scores(pred, gt, mask)
    p, g, m = torch.from_numpy(pred), torch.from_numpy(gt), torch.from_numpy(mask)
    assert row["psnr"] == pytest.approx(appearance.psnr(p, g, m).item(), rel=1e-6)
    assert row["ssim"] == pytest.approx(appearance.ssim(p, g, m).item(), rel=1e-6)


def test_face_regions_reads_the_export(tmp_path):
    face = np.zeros((32, 32), np.uint8)
    face[8:24, 8:24] = 255
    write_image(tmp_path / "eval" / "000003.png", face)
    write_json(tmp_path / "eval" / "eval.json", {"frames": [{"file": "000003.png", "face": "eval/000003.png",
                                                              "source_index": 42}]})
    regions = evaluate.face_regions(tmp_path)
    mask, src = regions["000003.png"]
    assert src == 42 and mask.sum() == 256
    assert evaluate.face_regions(tmp_path / "missing") == {}


def test_table_uses_common_frames():
    def run(psnrs, sources):
        rows = [{"psnr": p, "ssim": 0.9, "source_index": s} for p, s in zip(psnrs, sources)]
        return evaluate.summarize(rows, train_frames=5)

    a = run([30.0, 31.0, 20.0], [10, 20, 30])
    b = run([29.0, 30.0], [10, 20])  # frame 30 not tracked in b
    t = evaluate.table({"a": a, "b": b})
    assert "scored by every run: 2" in t and "| a | 5 | 30.50 dB" in t and "| b | 5 | 29.50 dB" in t
    assert "(reference)" in t and "-1.00 dB" in t
    assert a["face_psnr_ci"][0] <= a["face_psnr"] <= a["face_psnr_ci"][1] and a["face_lpips_ci"] is None
