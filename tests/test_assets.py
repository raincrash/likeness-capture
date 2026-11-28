"""The bundled ICT files are a copy of likeness's (scripts/sync_ict.py). Checked when a likeness checkout sits
next to this repo; skipped otherwise."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from likeness_capture.ict.model import assets_dir

LIKENESS_ICT = Path(__file__).resolve().parents[2] / "likeness" / "public" / "ict"


@pytest.mark.skipif(not LIKENESS_ICT.is_dir(), reason="no likeness checkout next to this repo")
@pytest.mark.parametrize("name", ["ict.json", "ict.bin", "ict-landmarks.json", "ict-landmarks.bin"])
def test_bundled_ict_matches_likeness(name):
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    assert digest(assets_dir() / name) == digest(LIKENESS_ICT / name), "run scripts/sync_ict.py"
