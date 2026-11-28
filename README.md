<h1 align="center">likeness-capture</h1>

<p align="center">
  <strong>Turn a video of a face into a training-ready dataset for Gaussian-splat avatars, on a Mac.</strong><br/>
  Frame selection, face tracking, SAM 2.1 masks, ViTMatte hair alpha, depth and normals, in native MLX.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-3b82f6"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-3b82f6">
  <img alt="MLX" src="https://img.shields.io/badge/MLX-Apple%20silicon-3b82f6">
</p>

<p align="center">
  <img src="docs/images/stages-insta.jpg" width="100%" alt="Three frames of INSTA person_0004: the face crop, the alpha matte, the tracked face mesh, depth and normals" />
</p>
<p align="center"><sub>INSTA <code>person_0004</code>: face crop, alpha matte, tracked ICT-FaceKit mesh, depth, normals.</sub></p>

One command turns a phone, webcam or studio recording into face crops with alpha, per-frame cameras and
expression weights, depth and normals, ready for [likeness-splat](https://github.com/raincrash/likeness-splat),
nerfstudio or COLMAP.

- Native MLX ports of SAM 2.1, ViTMatte and Depth Anything V2, verified against PyTorch
- Face tracking and focal-length estimation from [likeness](https://github.com/raincrash/likeness)
- Works on upper-body and wide shots: the models run on a crop around the head
- Accuracy-first defaults, a fixed held-out set for evaluation, permissive licences only

## Quick start

Needs an Apple-silicon Mac, [uv](https://docs.astral.sh/uv/) and ffmpeg (`brew install uv ffmpeg`).

```bash
git clone https://github.com/raincrash/likeness-capture && cd likeness-capture
uv sync --all-extras
uv run likeness-capture fetch sam2.1-hiera-large vitmatte-base depth-anything-v2-small mediapipe-face-landmarker
```

```bash
uv run likeness-capture run me.mp4 --out data/me                 # a face: dataset for likeness-splat
uv run likeness-capture run frames/ --out data/x --hfov 12.3     # an image folder, field of view known
uv run likeness-capture run room.mp4 --out data/room --scene     # a static scene: COLMAP cameras, nerfstudio
```

Best input: 1–2 minutes of one face, neutral for the first 2 s, then head turns, talking and expressions.
`--quick` makes a faster preview.

## Output

```
data/me/
  000000.png …          512×512 RGBA face crops (alpha = head and hair)
  frames.json           per frame: camera (R, t, fx, fy, cx, cy), 57 ICT expression weights, train/test split
  eval/                 held-out frames' face regions (for scoring)
  report.html           contact sheet, pose coverage, timings, licences
  LICENSES.json
  .work/                cached stage outputs (safe to delete once you're done)
```

`--formats likeness-splat,nerfstudio,colmap` adds full frames, masks, 16-bit depth and `transforms.json` (with the
held-out split) for nerfstudio, and a COLMAP text model; scene mode writes those by default.

## Stages

| Stage | Does | Model |
|---|---|---|
| `ingest` | picks sharp, varied face frames; holds out 30 | MediaPipe |
| `intrinsics` | focal length from the face | ICT-FaceKit |
| `track` | camera, expressions, face shape per frame | MediaPipe, ICT-FaceKit |
| `segment` | head and hair mask | SAM 2.1 |
| `matte` | hair alpha | ViTMatte |
| `smooth` | temporal alpha smoothing | |
| `priors` | depth and normals | Depth Anything V2 Small |
| `cameras` | SfM (scene mode) | COLMAP |
| `export` | likeness-splat, nerfstudio, COLMAP | |

Stages are cached; `--from`, `--to` and `--force` control re-runs. `--set key=value` overrides any setting.
Benchmark datasets (e.g. INSTA): `--holdout-tail 350 --crop full --segment-model input --hfov 12.34`, plus
`--set face_change=0 --set blend_change=0 --set drop_blurry=0` to keep every training frame.

## Use the models in your own code

```python
from likeness_capture import Sam2Video, Matter, DepthEstimator

sam = Sam2Video.from_pretrained("sam2.1-hiera-large")
sam.init(frames)                                    # image paths or (H, W, 3) uint8 arrays
sam.add_prompt(0, points=[[640, 360]])               # or box=[x0, y0, x1, y1]
masks = {i: logits > 0 for i, logits in sam.propagate()}

alpha = Matter("vitmatte-base")(frames[0], masks[0])   # (H, W) uint8 alpha
depth = DepthEstimator()(frames[0])                    # (H, W) relative inverse depth
```

## Results

<p align="center">
  <img src="docs/images/stages-upper-body.jpg" width="100%" alt="Two frames of an upper-body talking-head video: face crop, alpha matte, tracked mesh, depth and normals" />
</p>
<p align="center"><sub>In the wild: a 1080p upper-body video where the head is about 4% of the frame.</sub></p>

Avatars trained on these captures with [likeness-splat](https://github.com/raincrash/likeness-splat), scored on
held-out frames:

| Dataset | Held out | Train frames | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Face PSNR ↑ | Face SSIM ↑ | Face LPIPS ↓ |
|---|---|---|---|---|---|---|---|---|
| INSTA `person_0004` (60k steps) | last 350 frames (paper protocol) | 1110 | 24.60 | 0.895 | 0.113 | 31.00 | 0.868 | 0.086 |
| Upper-body video, 90 s (30k steps) | 30 frames across the clip | 1125 | 31.46 | 0.946 | 0.040 | 27.67 | 0.863 | 0.076 |

Scores are computed with [likeness-metrics](https://github.com/raincrash/likeness-metrics)
(`likeness_capture.evaluate`, extra `eval`). PSNR/SSIM/LPIPS are over the 512 px frame on black; the face scores are inside the face landmarks' hull, so they
don't depend on the masks. INSTA's test frames are mostly strong head turns, where silhouette misalignment
dominates the full-frame score.

MLX ports against transformers (pretrained, float32):

| Model | Max error (relative) |
|---|---|
| SAM 2.1 Hiera-L / Hiera-S | 4.7e-5 / 2.7e-6 |
| ViTMatte-B / ViTMatte-S | 2.1e-5 / 1.5e-5 |
| Depth Anything V2 Small | 2.6e-6 |

## Part of the likeness pipeline

Capture here, train and view in [likeness-splat](https://github.com/raincrash/likeness-splat), drive live with
[likeness](https://github.com/raincrash/likeness), and measure the result with
[likeness-metrics](https://github.com/raincrash/likeness-metrics). Walkthrough: likeness-splat's README.

## Limitations

- Focal length needs head turns and a not-too-long lens; otherwise pass `--hfov` (the stage warns).
- One subject per video.
- Depth is relative, not metric.

## Development

```bash
uv run pytest                                  # unit and parity tests (parity needs the dev group: torch, transformers)
uv run python bench/bench_sam2.py              # speed benchmarks: bench_sam2, bench_vitmatte, bench_depth
uv run python scripts/sync_ict.py ../likeness  # refresh the bundled ICT files from likeness
```

## Licence

MIT. The bundled ICT-FaceKit model files are MIT ([ICT-VGL](https://github.com/ICT-VGL/ICT-FaceKit)). Model
weights keep their own licences, listed by `likeness-capture models` and in each run's `LICENSES.json`. INSTA
frames are shown for non-commercial research ([INSTA](https://github.com/Zielon/INSTA)); the dataset isn't redistributed.
