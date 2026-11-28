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

    def make(name, config=(), depends=(), enabled=lambda cfg: True):
        def fn(ctx):
            calls.append(name)
            (ctx.dir(name) / "out.txt").write_text(str(ctx.cfg.get("x")))
            ctx.licenses.use(ModelCard(f"m-{name}", "MIT", "src"))
            return {"n": 1}

        stages[name] = pipeline.Stage(name, fn, config, depends, enabled)

    make("a", config=("x",))
    make("b", depends=("a",), enabled=lambda cfg: not cfg.get("no_b"))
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


def test_disabled_stage_outputs_are_removed(tmp_path, fake_stages):
    """e.g. --no-smooth after a smoothed run: later stages must not find the old smooth/alpha."""
    pipeline.run(_ctx(tmp_path, x=1))
    assert (tmp_path / "out" / ".work" / "b" / "out.txt").exists()
    pipeline.run(_ctx(tmp_path, x=1, no_b=True))
    assert not (tmp_path / "out" / ".work" / "b").exists()


def test_from_refuses_stale_earlier_stages(tmp_path, fake_stages):
    pipeline.run(_ctx(tmp_path, x=1))
    fake_stages.clear()
    with pytest.raises(pipeline.StageError, match="a is out of date for these settings; .* --from a"):
        pipeline.run(_ctx(tmp_path, x=2), start="b")
    assert fake_stages == []
    pipeline.run(_ctx(tmp_path, x=2), start="a", stop="a")  # out-of-date stages after --to are just not run
    assert fake_stages == ["a"]


def test_from_to_names_are_checked(tmp_path, fake_stages):
    with pytest.raises(pipeline.StageError, match="--from nope: unknown stage; stages: a, b, c"):
        pipeline.run(_ctx(tmp_path, x=1), start="nope")
    with pytest.raises(pipeline.StageError, match="--to b: that stage is disabled"):
        pipeline.run(_ctx(tmp_path, x=1, no_b=True), stop="b")


def test_source_change_invalidates(tmp_path, fake_stages):
    src = tmp_path / "src.mp4"
    src.write_bytes(b"first take")
    pipeline.run(_ctx(tmp_path, x=1))
    fake_stages.clear()
    src.write_bytes(b"second take, longer")
    pipeline.run(_ctx(tmp_path, x=1))
    assert fake_stages == ["a", "b", "c"]


def test_folder_source_stamp_sees_renames_and_edits(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    (d / "0.png").write_bytes(b"x")
    a = pipeline.source_stamp(d)
    (d / "0.png").rename(d / "1.png")
    assert pipeline.source_stamp(d) != a


def test_out_must_not_be_the_source_folder(tmp_path, fake_stages):
    with pytest.raises(pipeline.StageError, match="source's folder"):
        pipeline.run(pipeline.Context(source=tmp_path, out=tmp_path, cfg={"x": 1}, log=lambda s: None))
    assert fake_stages == []


def test_cli_reports_stage_errors_and_unknown_models(tmp_path, capsys):
    from likeness_capture.cli import main

    with pytest.raises(SystemExit, match="unknown model 'nope'; models: .*sam2.1-hiera-large"):
        main(["fetch", "nope"])
    with pytest.raises(SystemExit, match="--from nope: unknown stage"):
        main(["run", str(tmp_path / "v.mp4"), "--out", str(tmp_path / "o"), "--from", "nope"])
