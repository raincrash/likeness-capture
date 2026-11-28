"""Shared synthetic data for the stage tests. Everything is generated on the fly; nothing is downloaded."""

from __future__ import annotations

import os

# torch (parity tests) and pycolmap (cameras tests) each bundle their own libomp. Loading both into one
# process makes libomp abort() unless duplicates are allowed. Test-only: the pipeline never imports torch.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Parity tests compare float32 against PyTorch; MLX on M5 otherwise runs float32 matmuls as TF32 (~1e-3).
os.environ.setdefault("MLX_ENABLE_TF32", "0")

from pathlib import Path

import cv2
import numpy as np
import pytest

from likeness_capture.cli import DEFAULTS
from likeness_capture.core.pipeline import Context


def texture(h: int, w: int, seed: int = 0) -> np.ndarray:
    """A colourful multi-scale noise texture (rich in corners and edges), (h, w, 3) uint8 RGB."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w, 3), np.float32)
    for cell in (4, 16, 48):
        small = rng.random((max(2, h // cell), max(2, w // cell), 3)).astype(np.float32)
        acc += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    acc -= acc.min()
    return (255 * acc / acc.max()).astype(np.uint8)


def make_ctx(tmp_path: Path, source: Path | None = None, **cfg) -> Context:
    """A pipeline Context writing into tmp_path/out, with DEFAULTS overridden by ``cfg``."""
    return Context(source=source or tmp_path, out=tmp_path / "out", cfg={**DEFAULTS, **cfg}, log=lambda s: None)


# The synthetic video: a texture panning right PAN px per frame. Source frames 10, 11 and 12 are the same
# image (an encoder-style freeze), and frames 20 and 35 are heavily blurred.
VIDEO_FRAMES = 48
VIDEO_SIZE = (320, 240)  # w, h
PAN = 8
DUPLICATES = (11, 12)  # copies of frame 10
BLURRED = (20, 35)


def video_frame(i: int) -> np.ndarray:
    w, h = VIDEO_SIZE
    tex = texture(h, w + PAN * VIDEO_FRAMES, seed=1)
    j = 10 if i in DUPLICATES else i
    img = tex[:, PAN * j: PAN * j + w].copy()
    if i in BLURRED:
        img = cv2.GaussianBlur(img, (0, 0), 6)
    return img


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("video") / "pan.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24.0, VIDEO_SIZE)
    for i in range(VIDEO_FRAMES):
        writer.write(cv2.cvtColor(video_frame(i), cv2.COLOR_RGB2BGR))
    writer.release()
    return path
