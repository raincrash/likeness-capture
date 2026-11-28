import json
import re

import cv2
import numpy as np
import pytest
from conftest import make_ctx, texture

from likeness_capture.core.artifacts import frame_name, write_image, write_json
from likeness_capture.core.licenses import ModelCard
from likeness_capture.stages import report

FRONTAL = np.diag([1.0, -1.0, -1.0])  # ICT model -> OpenCV camera for a face looking into the lens


def turned(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """R_wc of a head turned by yaw (about model y) and then pitched (about model x)."""
    Ry, _ = cv2.Rodrigues(np.array([0.0, np.radians(yaw_deg), 0.0]))
    Rx, _ = cv2.Rodrigues(np.array([-np.radians(pitch_deg), 0.0, 0.0]))
    return FRONTAL @ Rx @ Ry


def test_head_yaw_pitch():
    assert report.head_yaw_pitch(FRONTAL) == pytest.approx((0, 0), abs=1e-9)
    assert report.head_yaw_pitch(turned(yaw_deg=30)) == pytest.approx((30, 0), abs=1e-6)
    assert report.head_yaw_pitch(turned(pitch_deg=20)) == pytest.approx((0, 20), abs=1e-6)
    # A camera looking down world +z: yaw 0, pitch 0.
    assert report.view_yaw_pitch(np.eye(3)) == pytest.approx((0, 0), abs=1e-9)


def test_report_is_self_contained(tmp_path):
    ctx = make_ctx(tmp_path, mode="avatar")
    n = 40
    frames, tframes = [], []
    (ctx.work / "priors" / "depth").mkdir(parents=True)
    for k in range(n):
        write_image(ctx.work / "ingest" / "frames" / frame_name(k), texture(90, 120, seed=k))
        write_image(ctx.work / "smooth" / "alpha" / frame_name(k), np.tile(np.linspace(0, 255, 120, dtype=np.uint8), (90, 1)))
        np.save(ctx.work / "priors" / "depth" / frame_name(k, "npy"), np.random.rand(90, 120).astype(np.float16))
        frames.append({"index": k, "file": frame_name(k), "source_index": 2 * k, "time": k / 15, "sharpness": 10.0})
        tframes.append({"index": k, "ok": k % 5 != 0, "R_wc": turned(k - 20, (k % 7) - 3).ravel().tolist(),
                        "t_wc": [0, 0, 0.6], "weights": [], "landmarks2d": []})
    write_json(ctx.work / "ingest" / "frames.json", {"fps": 30, "width": 120, "height": 90, "source_frames": 80, "frames": frames})
    write_json(ctx.work / "track" / "track.json", {"identity": [], "expression_names": [], "frames": tframes})
    write_json(ctx.work / "ingest" / "done.json", {"key": "x", "seconds": 1.5, "summary": {}, "licenses": []})
    ctx.timings = {"track": 3.25}
    ctx.summaries = {"ingest": {"kept": n, "source_kind": "video"}, "export": {"likeness-splat": 32}}
    ctx.licenses.use(ModelCard("sam2.1-hiera-small", "Apache-2.0", "https://github.com/facebookresearch/sam2",
                               weights="facebook/sam2.1-hiera-small"))

    summary = report.run(ctx)
    doc = (ctx.out / "report.html").read_text()
    assert summary["frames_shown"] == 24 and summary["poses"] == 32
    assert doc.count("<figure>") == 24
    assert doc.count('src="data:image/jpeg;base64,') == 48  # frame + depth per cell
    assert doc.count("<circle") == 32
    assert not re.search(r'(src|href)="(?!data:)', doc) and "<script" not in doc and "<link" not in doc
    assert "prefers-color-scheme: dark" in doc
    assert "1.50 s" in doc and "3.25 s" in doc  # done.json seconds and ctx.timings
    assert "Apache-2.0" in doc and "all permissive" in doc
    assert "likeness-splat" in doc and json.loads(json.dumps(summary))


def test_report_without_optional_outputs(tmp_path):
    ctx = make_ctx(tmp_path, mode="scene")
    write_image(ctx.work / "ingest" / "frames" / frame_name(0), np.zeros((20, 30, 3), np.uint8))
    write_json(ctx.work / "ingest" / "frames.json", {"fps": 30, "width": 30, "height": 20, "source_frames": 1, "frames": [
        {"index": 0, "file": frame_name(0), "source_index": 0, "time": 0.0, "sharpness": 0.0}]})
    report.run(ctx)
    doc = (ctx.out / "report.html").read_text()
    assert doc.count("<figure>") == 1 and "No poses" in doc
