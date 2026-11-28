"""report: one self-contained ``<out>/report.html`` to eyeball a run (no external assets; images are inline JPEG).

Sections: a contact sheet of about ``SHEET`` evenly spaced frames (alpha overlay and depth thumbnail when those
exist), the pose coverage (yaw/pitch scatter, inline SVG), per-stage timings, the licence manifest and every
stage's summary.

Pose coverage. Avatar mode: the head's rotation relative to a frontal pose, from track.json's R_wc. ICT model
space faces +z; ``diag(1, -1, -1) @ R_wc`` maps model axes to OpenGL camera axes (y up, +z towards the viewer)
and is the identity for a frontal face, so the face direction ``f`` is its third column:
``yaw = atan2(f_x, f_z)`` (positive: turned to the image's right) and ``pitch = atan2(f_y, hypot(f_x, f_z))``
(positive: looking up). Scene mode: the cameras' viewing directions ``d = R_wc^T (0, 0, 1)`` in SfM world
space, ``yaw = atan2(d_x, d_z)``, ``pitch = asin(-d_y)`` (the SfM world's axes are arbitrary, so only the
spread is meaningful).
"""

from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..core.artifacts import alpha_dir, frame_name, frames_index, load_array, read_gray, read_json, read_rgb
from ..core.pipeline import ORDER, Context, stage

SHEET = 24  # frames in the contact sheet
THUMB_W = 200  # contact-sheet thumbnail width (px)
TINT = np.array([40, 160, 200], np.float32)  # background tint of the alpha overlay (RGB)


def jpeg_data_uri(rgb: np.ndarray, quality: int = 80) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _thumb(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (THUMB_W, max(1, round(h * THUMB_W / w))), interpolation=cv2.INTER_AREA)


def alpha_overlay(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The frame with its background (1 - alpha) dimmed and tinted, so the matte's edge is easy to judge."""
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    bg = 0.3 * rgb.astype(np.float32) + 0.7 * TINT
    return (a * rgb + (1 - a) * bg).astype(np.uint8)


def depth_colour(depth: np.ndarray) -> np.ndarray:
    """Relative inverse depth as an RGB inferno image, normalised to its 2nd..98th percentile."""
    d = np.nan_to_num(depth.astype(np.float32))
    lo, hi = np.percentile(d, [2, 98])
    g = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((255 * g).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def head_yaw_pitch(R_wc) -> tuple[float, float]:
    """Head yaw and pitch (degrees) relative to frontal, from an ICT-model-to-OpenCV-camera rotation."""
    f = (np.diag([1.0, -1.0, -1.0]) @ np.reshape(R_wc, (3, 3)))[:, 2]
    return math.degrees(math.atan2(f[0], f[2])), math.degrees(math.atan2(f[1], math.hypot(f[0], f[2])))


def view_yaw_pitch(R_wc) -> tuple[float, float]:
    """Yaw and pitch (degrees) of a camera's viewing direction in world space."""
    d = np.reshape(R_wc, (3, 3)).T @ [0.0, 0.0, 1.0]
    return math.degrees(math.atan2(d[0], d[2])), math.degrees(math.asin(float(np.clip(-d[1], -1, 1))))


def pose_svg(points: list[tuple[float, float]], *, width: int = 420, height: int = 320) -> str:
    """Inline SVG scatter of (yaw, pitch) degrees, coloured from first (light) to last (dark) frame."""
    m = 44
    ext = max(30.0, 15 * math.ceil(max([abs(v) for p in points for v in p] + [0]) / 15))
    sx = lambda yaw: m + (yaw + ext) / (2 * ext) * (width - 2 * m)  # noqa: E731
    sy = lambda pitch: height - m - (pitch + ext) / (2 * ext) * (height - 2 * m)  # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" class="plot" role="img" aria-label="pose coverage">']
    for v in np.arange(-ext, ext + 1e-6, 15):
        cls = "axis" if v == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{sx(v):.1f}" y1="{m}" x2="{sx(v):.1f}" y2="{height - m}"/>')
        parts.append(f'<line class="{cls}" x1="{m}" y1="{sy(v):.1f}" x2="{width - m}" y2="{sy(v):.1f}"/>')
        parts.append(f'<text x="{sx(v):.1f}" y="{height - m + 16}" text-anchor="middle">{v:.0f}</text>')
        parts.append(f'<text x="{m - 8}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:.0f}</text>')
    parts.append(f'<text x="{width / 2}" y="{height - 8}" text-anchor="middle" class="label">yaw (°)</text>')
    parts.append(f'<text x="14" y="{height / 2}" text-anchor="middle" class="label" '
                 f'transform="rotate(-90 14 {height / 2})">pitch (°)</text>')
    n = max(1, len(points) - 1)
    for k, (yaw, pitch) in enumerate(points):
        parts.append(f'<circle cx="{sx(yaw):.1f}" cy="{sy(pitch):.1f}" r="3.2" '
                     f'style="opacity:{0.35 + 0.65 * k / n:.2f}"><title>frame {k}: yaw {yaw:.1f}°, '
                     f'pitch {pitch:.1f}°</title></circle>')
    parts.append("</svg>")
    return "".join(parts)


def _poses(work: Path) -> tuple[str, list[tuple[float, float]]]:
    if (work / "track" / "track.json").exists():
        frames = read_json(work / "track" / "track.json")["frames"]
        return "head pose (track)", [head_yaw_pitch(f["R_wc"]) for f in frames if f["ok"]]
    if (work / "cameras" / "cameras.json").exists():
        frames = read_json(work / "cameras" / "cameras.json")["frames"]
        return "camera viewing directions (SfM)", [view_yaw_pitch(f["R_wc"]) for f in frames]
    return "", []


def _timings(ctx: Context) -> dict[str, float]:
    """Seconds per stage: this run's timings, else what the stage's done.json recorded."""
    out = {}
    for name in ORDER:
        if name in ctx.timings:
            out[name] = ctx.timings[name]
        elif (ctx.work / name / "done.json").exists():
            out[name] = json.loads((ctx.work / name / "done.json").read_text()).get("seconds", 0.0)
    return out


def _value(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (dict, list)):
        return f"<code>{html.escape(json.dumps(v, default=str))}</code>"
    return html.escape(str(v))


def _contact_sheet(work: Path) -> str:
    frames = frames_index(work)["frames"]
    pick = sorted({round(x) for x in np.linspace(0, len(frames) - 1, min(SHEET, len(frames)))})
    try:
        alphas = alpha_dir(work)
    except FileNotFoundError:
        alphas = None
    depth = work / "priors" / "depth"
    cells = []
    for k in pick:
        f = frames[k]
        rgb = read_rgb(work / "ingest" / "frames" / f["file"])
        alpha_path = alphas / frame_name(f["index"]) if alphas else None
        if alpha_path and alpha_path.exists():
            rgb = alpha_overlay(rgb, read_gray(alpha_path))
        imgs = [f'<img src="{jpeg_data_uri(_thumb(rgb))}" alt="frame {f["index"]}">']
        d = load_array(depth, Path(frame_name(f["index"])).stem)
        if d is not None:
            imgs.append(f'<img src="{jpeg_data_uri(_thumb(depth_colour(d)))}" alt="depth {f["index"]}">')
        t = f.get("time")
        caption = f'#{f["index"]} · src {f["source_index"]}' + (f" · {t:.2f}s" if t is not None else "")
        cells.append(f'<figure>{"".join(imgs)}<figcaption>{caption}</figcaption></figure>')
    note = " Background tinted by (1 − alpha)." if alphas else ""
    note += " Depth: relative inverse depth, bright = near." if depth.is_dir() else ""
    return f'<p class="muted">{len(pick)} of {len(frames)} frames.{note}</p><div class="sheet">{"".join(cells)}</div>'


CSS = """
:root { --bg: #fbfbfa; --fg: #1d1f21; --muted: #6b7075; --card: #ffffff; --line: #e3e4e6; --accent: #2f7fb8;
        --bar: #cfe1ef; color-scheme: light dark; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #15171a; --fg: #e6e7e8; --muted: #9aa0a6; --card: #1d2024; --line: #2e3237; --accent: #6db3e8;
          --bar: #23425c; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
       font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 36px 0 12px; }
h3 { font-size: 14px; margin: 0 0 6px; color: var(--muted); font-weight: 600; }
.muted { color: var(--muted); } code { font: 12px ui-monospace, Menlo, monospace; word-break: break-all; }
section.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; }
.sheet { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 12px; }
figure { margin: 0; } figure img { width: 100%; display: block; border-radius: 6px; margin-bottom: 4px; }
figcaption { font-size: 12px; color: var(--muted); }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 6px 10px 6px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 600; } td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
.bar { height: 8px; background: var(--bar); border-radius: 4px; min-width: 2px; }
.ok { color: #2e9a5b; } .warn { color: #c9772b; }
.plot { width: 100%; max-width: 460px; height: auto; font-size: 11px; fill: var(--muted); }
.plot .grid { stroke: var(--line); } .plot .axis { stroke: var(--muted); stroke-width: 1; }
.plot circle { fill: var(--accent); } .plot .label { font-size: 12px; }
.summaries { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 12px; }
"""


@stage("report", config=("mode",), cache=False,
       depends=("ingest", "intrinsics", "track", "segment", "matte", "smooth", "priors", "cameras", "export"))
def run(ctx: Context) -> dict:
    work = ctx.work
    meta = frames_index(work)
    title, poses = _poses(work)
    timings = _timings(ctx)
    total = sum(timings.values()) or 1.0
    lic = ctx.licenses.manifest()

    rows = "".join(
        f'<tr><td>{html.escape(n)}</td><td class="num">{s:.2f} s</td>'
        f'<td style="width:55%"><div class="bar" style="width:{100 * s / total:.1f}%"></div></td></tr>'
        for n, s in timings.items())
    lic_rows = "".join(
        f'<tr><td>{html.escape(m["name"])}</td><td>{html.escape(m["licence"])}</td>'
        f'<td><code>{html.escape(m.get("weights") or "")}</code></td><td><code>{html.escape(m["source"])}</code></td>'
        f'<td class="muted">{html.escape(m.get("note") or "")}</td></tr>' for m in lic["models"])
    perm = ('<span class="ok">all permissive</span>' if lic["all_permissive"]
            else '<span class="warn">includes non-permissive licences: the output inherits their terms</span>')
    summaries = "".join(
        f'<section class="card"><h3>{html.escape(name)}</h3><table>'
        + "".join(f"<tr><th>{html.escape(str(k))}</th><td>{_value(v)}</td></tr>" for k, v in s.items())
        + "</table></section>"
        for name, s in ctx.summaries.items() if s)
    pose_html = (f'<p class="muted">{html.escape(title)}, {len(poses)} frames; later frames darker.</p>{pose_svg(poses)}'
                 if poses else '<p class="muted">No poses (neither track nor cameras ran).</p>')

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>likeness-capture report</title><style>{CSS}</style></head>
<body><main>
<h1>likeness-capture report</h1>
<p class="muted"><code>{html.escape(str(ctx.source))}</code> → <code>{html.escape(str(ctx.out))}</code> ·
{html.escape(str(ctx.cfg.get("mode")))} mode · {len(meta["frames"])} frames at {meta["width"]}×{meta["height"]} ·
{sum(timings.values()):.1f} s</p>
<h2>Contact sheet</h2>{_contact_sheet(work)}
<h2>Pose coverage</h2><section class="card">{pose_html}</section>
<h2>Timings</h2><section class="card"><table><tr><th>stage</th><th>time</th><th></th></tr>{rows}</table></section>
<h2>Licences</h2><section class="card"><p>{perm}</p><table>
<tr><th>model</th><th>licence</th><th>weights</th><th>source</th><th>note</th></tr>{lic_rows}</table></section>
<h2>Stage summaries</h2><div class="summaries">{summaries}</div>
</main></body></html>
"""
    path = ctx.out / "report.html"
    path.write_text(doc)
    return {"path": str(path.relative_to(ctx.out)), "frames_shown": min(SHEET, len(meta["frames"])),
            "poses": len(poses), "bytes": path.stat().st_size}
