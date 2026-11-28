"""The public model API (likeness_capture.Matter, DepthEstimator, Sam2Video) on real weights, when present."""

from __future__ import annotations

import numpy as np
import pytest

import likeness_capture as lc
from likeness_capture.core.weights import resolve


def _have(*names):
    try:
        for n in names:
            resolve(n)
        return True
    except FileNotFoundError:
        return False


@pytest.mark.weights
@pytest.mark.skipif(not _have("vitmatte-small", "depth-anything-v2-small", "sam2.1-hiera-small"), reason="no weights")
def test_public_api_end_to_end():
    h, w = 240, 320
    yy, xx = np.mgrid[:h, :w]
    img = np.full((h, w, 3), 30, np.uint8)
    disc = (xx - 160) ** 2 + (yy - 120) ** 2 < 70**2
    img[disc] = (220, 180, 150)
    sam = lc.Sam2Video.from_pretrained("sam2.1-hiera-small")
    sam.init([img])
    mask = sam.add_prompt(0, points=[[160, 120]]) > 0
    assert (mask & disc).sum() / (mask | disc).sum() > 0.9
    alpha = lc.Matter("vitmatte-small")(img, mask)
    assert alpha.shape == (h, w) and alpha[120, 160] == 255 and alpha[5, 5] == 0
    depth = lc.DepthEstimator()(img)
    assert depth.shape == (h, w) and np.isfinite(depth).all()
