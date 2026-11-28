"""Stage runner: ordered stages, each caching its outputs in <out>/.work/<stage>/.

A stage is a function ``run(ctx: Context) -> dict`` registered with :func:`stage`. It reads the outputs of
earlier stages from their work folders (see ``Context.dir``), writes its own, and returns a small JSON-able
summary. A stage is skipped when its folder holds a ``done.json`` whose key (the config fields the stage
declared, the source's size and modification time, plus the keys of the stages it depends on) matches the
current run. A stage disabled for this run has its work folder removed, so later stages can't read stale outputs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from .licenses import LicenseLog


@dataclass
class Context:
    source: Path
    out: Path
    cfg: dict[str, Any]
    licenses: LicenseLog = field(default_factory=LicenseLog)
    timings: dict[str, float] = field(default_factory=dict)
    summaries: dict[str, dict] = field(default_factory=dict)
    log: Callable[[str], None] = partial(print, flush=True)

    @property
    def work(self) -> Path:
        return self.out / ".work"

    def dir(self, stage_name: str) -> Path:
        """Work folder of a stage (created on demand)."""
        d = self.work / stage_name
        d.mkdir(parents=True, exist_ok=True)
        return d


@dataclass
class Stage:
    name: str
    fn: Callable[[Context], dict]
    config_keys: tuple[str, ...]
    depends: tuple[str, ...]
    enabled: Callable[[dict], bool]
    cache: bool = True


STAGES: dict[str, Stage] = {}


def stage(
    name: str,
    *,
    config: tuple[str, ...] = (),
    depends: tuple[str, ...] = (),
    enabled: Callable[[dict], bool] = lambda cfg: True,
    cache: bool = True,
):
    """Register a stage. ``config`` names the cfg fields that change its output; ``cache=False`` re-runs it
    every time (e.g. the report, which shows this run's timings)."""

    def wrap(fn: Callable[[Context], dict]) -> Callable[[Context], dict]:
        STAGES[name] = Stage(name, fn, tuple(config), tuple(depends), enabled, cache)
        return fn

    return wrap


ORDER = ["ingest", "intrinsics", "track", "segment", "matte", "smooth", "priors", "cameras", "export", "report"]


class StageError(ValueError):
    """A ``--from`` / ``--to`` request the cached stages can't satisfy (the CLI prints it without a traceback)."""


def source_stamp(path: Path) -> list | None:
    """What identifies the source's content cheaply: (size, mtime_ns) of a file, or of every file in a folder."""
    path = Path(path)
    if path.is_dir():
        return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(path.iterdir()) if p.is_file()]
    if path.exists():
        return [path.stat().st_size, path.stat().st_mtime_ns]
    return None


def _key(st: Stage, ctx: Context, keys: dict[str, str], stamp: list | None) -> str:
    payload = {
        "stage": st.name,
        "source": str(ctx.source.resolve()),
        "stamp": stamp,
        "cfg": {k: ctx.cfg.get(k) for k in st.config_keys},
        "deps": {d: keys.get(d) for d in st.depends},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run(ctx: Context, *, start: str | None = None, stop: str | None = None, force: bool = False) -> dict:
    """Run the enabled stages in ORDER, from ``start`` to ``stop`` inclusive."""
    from .. import stages  # noqa: F401  (registers the stages)

    registered = [n for n in ORDER if n in STAGES]
    names = [n for n in registered if STAGES[n].enabled(ctx.cfg)]
    for flag, n in (("--from", start), ("--to", stop)):
        if n is not None and n not in registered:
            raise StageError(f"{flag} {n}: unknown stage; stages: {', '.join(registered)}")
        if n is not None and n not in names:
            raise StageError(f"{flag} {n}: that stage is disabled for these settings")
    lo = names.index(start) if start else 0
    hi = names.index(stop) + 1 if stop else len(names)
    src_dir = ctx.source if ctx.source.is_dir() else ctx.source.parent
    if ctx.out.resolve() == src_dir.resolve():
        raise StageError(f"--out {ctx.out} is the source's folder; export writes frames there: pick another folder")
    stamp = source_stamp(ctx.source)
    keys: dict[str, str] = {}
    ctx.out.mkdir(parents=True, exist_ok=True)
    for n in registered:
        if n not in names and (ctx.work / n).exists():
            shutil.rmtree(ctx.work / n)
    for i, name in enumerate(names):
        st = STAGES[name]
        key = _key(st, ctx, keys, stamp)
        keys[name] = key
        done = ctx.work / name / "done.json"
        cached = done.exists() and json.loads(done.read_text()).get("key") == key
        if i < lo and not cached:
            raise StageError(f"{name} is out of date for these settings; run without --from or with --from {name}")
        if i < lo or i >= hi:
            if cached:
                ctx.summaries[name] = json.loads(done.read_text()).get("summary", {})
                ctx.licenses.extend(json.loads(done.read_text()).get("licenses", []))
            continue
        if cached and not force and st.cache:
            rec = json.loads(done.read_text())
            ctx.summaries[name] = rec.get("summary", {})
            ctx.timings[name] = rec.get("seconds", 0.0)
            ctx.licenses.extend(rec.get("licenses", []))
            ctx.log(f"[{name}] cached")
            continue
        if (ctx.work / name).exists():
            shutil.rmtree(ctx.work / name)
        ctx.log(f"[{name}] running")
        before = len(ctx.licenses.entries)
        t0 = time.perf_counter()
        summary = st.fn(ctx) or {}
        dt = time.perf_counter() - t0
        ctx.timings[name] = dt
        ctx.summaries[name] = summary
        ctx.dir(name)
        done.write_text(
            json.dumps(
                {"key": key, "seconds": dt, "summary": summary, "licenses": ctx.licenses.entries[before:]},
                indent=2,
                default=str,
            )
        )
        ctx.log(f"[{name}] done in {dt:.1f}s {summary if summary else ''}")
    (ctx.out / "LICENSES.json").write_text(json.dumps(ctx.licenses.manifest(), indent=2))
    (ctx.out / "timings.json").write_text(json.dumps(ctx.timings, indent=2))
    return ctx.summaries
