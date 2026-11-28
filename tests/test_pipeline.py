"""Stage runner: ordering, caching, invalidation and licence gating."""

from __future__ import annotations

import json

import pytest

from likeness_capture.core import pipeline
from likeness_capture.core.licenses import LicenseLog, ModelCard


@pytest.fixture
def fake_stages(monkeypatch):
    calls: list[str] = []
    stages = {}

    def make(name, config=(), depends=()):
        def fn(ctx):
            calls.append(name)
            (ctx.dir(name) / "out.txt").write_text(str(ctx.cfg.get("x")))
            ctx.licenses.use(ModelCard(f"m-{name}", "MIT", "src"))
            return {"n": 1}

        stages[name] = pipeline.Stage(name, fn, config, depends, lambda cfg: True)

    make("a", config=("x",))
    make("b", depends=("a",))
    make("c")
    monkeypatch.setattr(pipeline, "STAGES", stages)
    monkeypatch.setattr(pipeline, "ORDER", ["a", "b", "c"])
    return calls


def _ctx(tmp_path, **cfg):
    return pipeline.Context(source=tmp_path / "src.mp4", out=tmp_path / "out", cfg=cfg, log=lambda s: None)


def test_runs_in_order_then_caches(tmp_path, fake_stages):
    pipeline.run(_ctx(tmp_path, x=1))
    assert fake_stages == ["a", "b", "c"]
    pipeline.run(_ctx(tmp_path, x=1))
    assert fake_stages == ["a", "b", "c"]  # all cached
    lic = json.loads((tmp_path / "out" / "LICENSES.json").read_text())
    assert {m["name"] for m in lic["models"]} == {"m-a", "m-b", "m-c"} and lic["all_permissive"]


def test_config_change_invalidates_dependents_only(tmp_path, fake_stages):
    pipeline.run(_ctx(tmp_path, x=1))
    fake_stages.clear()
    pipeline.run(_ctx(tmp_path, x=2))
    assert fake_stages == ["a", "b"]


def test_from_to_and_force(tmp_path, fake_stages):
    pipeline.run(_ctx(tmp_path, x=1), stop="a")
    assert fake_stages == ["a"]
    fake_stages.clear()
    pipeline.run(_ctx(tmp_path, x=1), start="b", force=True)
    assert fake_stages == ["b", "c"]


def test_noncommercial_needs_opt_in():
    card = ModelCard("nc", "CC-BY-NC-4.0", "src")
    with pytest.raises(PermissionError):
        LicenseLog().use(card)
    log = LicenseLog()
    log.use(card, allow_noncommercial=True)
    assert not log.manifest()["all_permissive"]
