import shutil

import cv2
import numpy as np
import pytest
from conftest import make_ctx, texture

from likeness_capture.core.artifacts import frame_name, read_json, write_image, write_json
from likeness_capture.stages import cameras

W, H, F, N, L = 320, 240, 260.0, 14, 4.0


def look_at(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV world-to-camera (R, t) of a camera at ``eye`` looking at ``target`` (world y up)."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ eye


def render(R: np.ndarray, t: np.ndarray, textures: list[np.ndarray]) -> np.ndarray:
    """Ray-cast the inside corner of a textured box: the planes x = 0, y = 0 and z = 0, each L x L."""
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    d = np.stack([(xx - W / 2) / F, (yy - H / 2) / F, np.ones_like(xx)], -1) @ R  # world ray directions
    eye = -R.T @ t
    img = np.zeros((H, W, 3), np.float32)
    best = np.full((H, W), np.inf)
    for axis, tex in enumerate(textures):
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -eye[axis] / d[..., axis]
        p = eye + s[..., None] * d
        u, v = [p[..., a] for a in range(3) if a != axis]
        hit = (s > 0) & (s < best) & (u >= 0) & (u <= L) & (v >= 0) & (v <= L)
        n = tex.shape[0]
        mx, my = (u / L * (n - 1)).astype(np.float32), (v / L * (n - 1)).astype(np.float32)
        img[hit] = cv2.remap(tex, mx, my, cv2.INTER_LINEAR)[hit]
        best = np.where(hit, s, best)
    return img.astype(np.uint8)


def true_poses() -> list[tuple[np.ndarray, np.ndarray]]:
    target = np.array([0.8, 0.8, 0.8])
    return [look_at(np.array([3.0 + 0.5 * np.sin(a), 2.0 + 0.2 * np.cos(a), 3.0 - 0.5 * np.sin(a)]) + [0.1 * k, 0, 0], target)
            for k, a in enumerate(np.linspace(-0.6, 0.6, N))]


@pytest.fixture(scope="module")
def scene_ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("scene")
    ctx = make_ctx(tmp, mode="scene")
    textures = [texture(400, 400, seed=10 + i).astype(np.float32) for i in range(3)]
    frames = []
    for k, (R, t) in enumerate(true_poses()):
        write_image(ctx.work / "ingest" / "frames" / frame_name(k), render(R, t, textures))
        frames.append({"index": k, "file": frame_name(k), "source_index": k, "time": k / 30, "sharpness": 1.0})
    write_json(ctx.work / "ingest" / "frames.json", {"fps": 30, "width": W, "height": H, "source_frames": N, "frames": frames})
    write_json(ctx.work / "intrinsics" / "intrinsics.json", {"fx": F, "fy": F, "cx": W / 2, "cy": H / 2, "width": W,
                                                            "height": H, "hfov_deg": 63.2, "method": "fixed"})
    return ctx


def rel_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def test_sfm_recovers_the_camera_path(scene_ctx):
    summary = cameras.run(scene_ctx)
    assert summary["registered"] == N and summary["points"] > 100
    cams = read_json(scene_ctx.work / "cameras" / "cameras.json")
    assert cams["points"] == "points.npy" and cams["registered"] == N
    assert cams["camera"]["fx"] == pytest.approx(F, rel=0.02)
    pts = np.load(scene_ctx.work / "cameras" / "points.npy")
    assert pts.shape[1] == 6 and pts.dtype == np.float32
    # Rotations between frames are gauge-invariant: compare them with the truth.
    truth = true_poses()
    est = [np.reshape(f["R_wc"], (3, 3)) for f in cams["frames"]]
    for a, b in [(0, N - 1), (0, N // 2), (3, 9)]:
        assert rel_angle(est[a], est[b]) == pytest.approx(rel_angle(truth[a][0], truth[b][0]), abs=0.5)
    assert {"name": "colmap", "licence": "BSD-3-Clause"}.items() <= scene_ctx.licenses.entries[0].items()


def test_segment_masks_restrict_features(scene_ctx, tmp_path):
    ctx = make_ctx(tmp_path, mode="scene")
    shutil.copytree(scene_ctx.work / "ingest", ctx.work / "ingest")
    mask = np.zeros((H, W), np.uint8)
    mask[:, : W // 2] = 255  # the "subject" is the left half
    for k in range(N):
        write_image(ctx.work / "segment" / "masks" / frame_name(k), mask)
    assert cameras.run(ctx)["registered"] == N
    assert (ctx.work / "cameras" / "masks" / "000000.png.png").exists()
    # Every reconstructed point is seen in the left half (plus the dilation margin) of the first frame.
    cams = read_json(ctx.work / "cameras" / "cameras.json")
    f0, cam = cams["frames"][0], cams["camera"]
    X = np.load(ctx.work / "cameras" / "points.npy")[:, :3] @ np.reshape(f0["R_wc"], (3, 3)).T + f0["t_wc"]
    u = cam["fx"] * X[:, 0] / X[:, 2] + cam["cx"]
    assert np.mean(u < W / 2 + cameras.MASK_DILATE_PX + 5) > 0.95


def test_too_few_registered_frames_is_an_error(tmp_path):
    ctx = make_ctx(tmp_path, mode="scene")
    frames = []
    for k in range(6):  # featureless frames: nothing can be registered
        write_image(ctx.work / "ingest" / "frames" / frame_name(k), np.full((H, W, 3), 128, np.uint8))
        frames.append({"index": k, "file": frame_name(k), "source_index": k, "time": 0, "sharpness": 0})
    write_json(ctx.work / "ingest" / "frames.json", {"fps": 30, "width": W, "height": H, "source_frames": 6, "frames": frames})
    with pytest.raises(RuntimeError, match="COLMAP"):
        cameras.run(ctx)


def test_enabled_only_in_scene_mode():
    from likeness_capture.core.pipeline import STAGES

    assert STAGES["cameras"].enabled({"mode": "scene"}) and not STAGES["cameras"].enabled({"mode": "avatar"})
