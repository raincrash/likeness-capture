"""likeness-capture command line.

    likeness-capture run me.mp4 --out data/me            # avatar dataset for likeness-splat
    likeness-capture run room.mp4 --out data/room --scene
    likeness-capture fetch sam2.1-hiera-small            # download weights (explicit, once)
    likeness-capture models                              # models, licences and whether weights are local
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULTS: dict = {
    "mode": "avatar",  # "avatar" (face, likeness-splat) or "scene" (general 3DGS)
    # ingest
    "max_side": 3840,  # accuracy first: keep 4K detail (the neural stages work on the head crop)
    "stride": 1,
    "max_frames": 2000,  # training frames kept after selection
    "drop_blurry": 0.1,  # fraction of the blurriest frames to drop
    "dedupe": 0.997,  # drop a frame whose similarity to the last kept one exceeds this
    # avatar mode: select frames by the face instead (see stages/ingest.py)
    "face_select": True,
    "face_change": 0.01,  # mean landmark motion, fraction of the face size, that makes a frame new
    "blend_change": 0.1,  # ... or this change in any expression score
    # held-out evaluation frames (see stages/ingest.py and likeness_capture.evaluate)
    "holdout": 30,  # source frames held out from training, spread evenly in time
    "holdout_guard": 0.2,  # seconds around each held-out frame that training may not use
    "holdout_skip": 2.0,  # no held-out frames in the first seconds (likeness calibrates on them)
    "holdout_tail": 0,  # > 0: hold out the last N source frames instead (benchmark protocols, e.g. INSTA's 350)
    "crop": "face",  # export: square crop around the face, or "full" (centred square of the frame)
    # intrinsics
    "hfov": None,  # degrees; None = estimate
    "intrinsics": "auto",  # auto | fixed | face
    # track
    "track_smoothing": 0.1,  # One Euro filter strength on the expression weights (0 = per-frame, no filter)
    # segment / matte
    "segment_model": "sam2.1-hiera-large",
    "prompt": "auto",  # auto (face box in avatar mode, centre in scene mode) | "x,y" | "x0,y0,x1,y1"
    "matte_model": "vitmatte-base",  # or "vitmatte-small", or "none"
    "trimap_px": 12,
    "trimap_scale": "subject",  # band scales with the subject's size ("subject") or the frame's ("frame")
    "head_crop": True,  # avatar mode: run SAM 2.1 and depth on a fixed crop around the head (core/roi.py)
    "smooth": True,
    # priors
    "depth_model": "depth-anything-v2-small",  # or "none"
    # export
    "size": 512,
    "test_every": 10,
    "formats": ["likeness-splat"],  # avatar mode; scene mode exports nerfstudio + colmap. Add more with --formats
    "allow_noncommercial": False,
    "dtype": "float32",  # accuracy first: float16 moves alpha by up to 28/255 at hair edges
}


def _parse_run(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="likeness-capture run", description="Video to a training-ready dataset")
    p.add_argument("source", type=Path, help="video file or folder of images")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scene", action="store_true", help="general scene (cameras by SfM) instead of a face")
    p.add_argument("--hfov", type=float, help="horizontal field of view in degrees (skips estimation)")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--stride", type=int)
    p.add_argument("--max-side", type=int)
    p.add_argument("--size", type=int, help="exported frame size for likeness-splat (square)")
    p.add_argument("--prompt", help='subject prompt: "x,y" point or "x0,y0,x1,y1" box on the first frame')
    p.add_argument("--segment-model", help="sam2.1-hiera-large (default), sam2.1-hiera-small, or input (frames already on black)")
    p.add_argument("--matte-model", help='matting model (vitmatte-small, vitmatte-base), or "none"')
    p.add_argument("--track-smoothing", type=float, help="tracker filter strength, 0 = none (default 0.1)")
    p.add_argument("--depth-model", help='depth model, or "none"')
    p.add_argument("--no-smooth", action="store_true")
    p.add_argument("--no-face-select", action="store_true", help="avatar mode: pick frames by whole-frame measures")
    p.add_argument("--no-head-crop", action="store_true", help="avatar mode: run SAM 2.1 and depth on full frames")
    p.add_argument("--trimap-scale", choices=["subject", "frame"])
    p.add_argument("--holdout", type=int, help="held-out evaluation frames (0 = none; default 30)")
    p.add_argument("--holdout-tail", type=int, help="hold out the last N frames instead (INSTA protocol: 350)")
    p.add_argument("--crop", choices=["face", "full"], help="export framing (full: frames already face-centred)")
    p.add_argument("--formats", help="comma-separated: likeness-splat,nerfstudio,colmap")
    p.add_argument("--allow-noncommercial", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="faster preview capture: float16, 1920 px, at most 600 frames (defaults favour accuracy)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any setting in DEFAULTS (VALUE parsed as JSON when possible), e.g. --set drop_blurry=0")
    p.add_argument("--from", dest="start", help="first stage to (re)run")
    p.add_argument("--to", dest="stop", help="last stage to run")
    p.add_argument("--force", action="store_true", help="ignore cached stage outputs")
    return p.parse_args(argv)


def config_from_args(a: argparse.Namespace) -> dict:
    cfg = dict(DEFAULTS)
    if a.scene:
        cfg["mode"] = "scene"
        cfg["formats"] = ["nerfstudio", "colmap"]
    for k in ("hfov", "max_frames", "stride", "max_side", "size", "prompt", "segment_model", "matte_model", "depth_model",
              "track_smoothing"):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    if a.hfov is not None:
        cfg["intrinsics"] = "fixed"
    if a.no_smooth:
        cfg["smooth"] = False
    if a.no_face_select:
        cfg["face_select"] = False
    if a.no_head_crop:
        cfg["head_crop"] = False
    if a.trimap_scale:
        cfg["trimap_scale"] = a.trimap_scale
    if a.holdout is not None:
        cfg["holdout"] = a.holdout
    if a.holdout_tail is not None:
        cfg["holdout_tail"] = a.holdout_tail
    if a.crop:
        cfg["crop"] = a.crop
    if a.formats:
        cfg["formats"] = [f.strip() for f in a.formats.split(",") if f.strip()]
    cfg["allow_noncommercial"] = a.allow_noncommercial
    for item in a.set:
        key, _, value = item.partition("=")
        if key not in DEFAULTS:
            raise SystemExit(f"unknown setting {key!r}; settings: {', '.join(DEFAULTS)}")
        try:
            cfg[key] = json.loads(value)
        except json.JSONDecodeError:
            cfg[key] = value
    if a.quick:
        cfg.update(dtype="float16", max_side=min(cfg["max_side"], 1920), max_frames=min(cfg["max_frames"], 600))
    return cfg


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "run":
        from .core.pipeline import Context, StageError, run

        a = _parse_run(rest)
        ctx = Context(source=a.source, out=a.out, cfg=config_from_args(a))
        try:
            run(ctx, start=a.start, stop=a.stop, force=a.force)
        except StageError as e:
            raise SystemExit(f"error: {e}") from None
        total = sum(ctx.timings.values())
        print(f"done: {a.out} ({total:.1f}s)")
        return 0
    if cmd in ("fetch", "models"):
        from . import models  # noqa: F401  (registers model cards)
        from .core.weights import REGISTRY, card_for, fetch, resolve

        if cmd == "fetch":
            for name in rest:
                try:
                    card = card_for(name)
                except KeyError as e:
                    raise SystemExit(f"error: {e.args[0]}") from None
                print(f"{name}: {card.weights} ({card.licence})")
                print(f"  -> {fetch(name)}")
            return 0
        for name, card in REGISTRY.items():
            try:
                resolve(name)
                have = "local"
            except FileNotFoundError:
                have = "-"
            print(f"{name:32s} {card.licence:16s} {have:6s} {card.weights or card.source}")
        return 0
    print(f"unknown command {cmd!r}\n{__doc__}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
