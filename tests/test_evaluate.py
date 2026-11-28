"""Held-out face scoring (likeness_capture.evaluate)."""

from __future__ import annotations

import numpy as np
import pytest

from likeness_capture import evaluate
from likeness_capture.core.artifacts import write_image, write_json


def test_psnr_and_ssim_only_look_inside_the_mask():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0, 1, (64, 64, 3)).astype(np.float32)
    pred = gt.copy()
    pred[:, 32:] = 0  # wrong outside the mask
    mask = np.zeros((64, 64), bool)
    mask[8:56, 4:24] = True
    assert evaluate.psnr(pred, gt, mask) > 100
    assert evaluate.ssim_map(gt, gt).min() == pytest.approx(1.0, abs=1e-5)
    noisy = np.clip(gt + rng.normal(0, 0.1, gt.shape), 0, 1).astype(np.float32)
    assert evaluate.face_scores(noisy, gt, mask)["psnr"] == pytest.approx(20.0, abs=0.6)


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
