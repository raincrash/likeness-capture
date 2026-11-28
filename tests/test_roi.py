"""Head region of interest (core.roi)."""

from __future__ import annotations

import numpy as np
import pytest

from likeness_capture.core.roi import head_box, head_roi, shift_prompt


def _face(cx, cy, w=40, h=50):
    a = np.linspace(0, 2 * np.pi, 478)
    return np.stack([cx + w / 2 * np.cos(a), cy + h / 2 * np.sin(a)], 1)


def test_head_box_adds_hair_ears_and_neck():
    x0, y0, x1, y1 = head_box(_face(500, 400), 1920, 1080)
    assert [x0, y0, x1, y1] == pytest.approx([480 - 6, 375 - 30, 520 + 6, 425 + 17.5], abs=0.01)


def test_roi_is_the_padded_union_of_head_boxes():
    track = {"frames": [{"ok": True, "landmarks2d": _face(500, 400).tolist()},
                        {"ok": True, "landmarks2d": _face(600, 420).tolist()},
                        {"ok": False, "landmarks2d": _face(1500, 900).tolist()}]}  # failed frames are ignored
    x0, y0, x1, y1 = head_roi(track, 1920, 1080)
    assert x0 < 474 and x1 > 626 and y0 < 345 and y1 > 462.5 and x1 < 700


def test_no_roi_when_the_head_fills_the_frame_or_nothing_tracked():
    assert head_roi({"frames": [{"ok": True, "landmarks2d": _face(256, 256, 300, 350).tolist()}]}, 512, 512) is None
    assert head_roi({"frames": [{"ok": False, "landmarks2d": []}]}, 512, 512) is None


def test_shift_prompt():
    p = shift_prompt({"box": [10, 20, 30, 40], "points": [[15, 25]], "labels": [1]}, 5, 10)
    assert p == {"box": [5, 10, 25, 30], "points": [[10, 15]], "labels": [1]}
