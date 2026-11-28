"""core.weights: unknown names and a failed direct download (no network: urlopen is faked)."""

from __future__ import annotations

import urllib.request

import pytest

from likeness_capture.core import weights
from likeness_capture.core.licenses import ModelCard


def test_unknown_model_names_are_listed():
    with pytest.raises(KeyError, match="unknown model 'nope'; models: "):
        weights.resolve("nope")
    with pytest.raises(KeyError, match="unknown model 'nope'"):
        weights.fetch("nope")


def test_failed_download_leaves_no_part_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LIKENESS_CAPTURE_WEIGHTS", str(tmp_path))
    monkeypatch.setitem(weights.REGISTRY, "direct", ModelCard("direct", "MIT", "x", url="https://example.invalid/m.task"))
    seen = {}

    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, *a):
            raise TimeoutError("read timed out")

    def urlopen(url, context=None, timeout=None):
        seen["timeout"] = timeout
        return Broken()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(TimeoutError):
        weights.fetch("direct")
    assert seen["timeout"] == weights.FETCH_TIMEOUT_S
    assert list((tmp_path / "direct").iterdir()) == []
