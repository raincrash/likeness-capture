import cv2
import numpy as np
import pytest
from conftest import make_ctx
from PIL import Image

from likeness_capture.core.artifacts import frame_name, read_gray, read_json, write_image, write_json
from likeness_capture.stages import export

W, H, F = 640, 480, 600.0
INTR = {"fx": F, "fy": F, "cx": W / 2, "cy": H / 2, "width": W, "height": H, "hfov_deg": 56.0, "method": "fixed"}
NOSE = np.array([0.0, 0.0, 0.1])  # a model-space point (m) we follow through the export
FACE = np.array([[x, y, 0.05] for x in np.linspace(-0.07, 0.07, 5) for y in np.linspace(-0.1, 0.08, 5)])
EXPR = ["browDown_L", "jawOpen", "mouthSmile_R"]


def pose(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Model -> OpenCV camera: frontal (y and z flipped), turned a little per frame, 0.6 m away."""
    R_turn, _ = cv2.Rodrigues(np.array([0.05 * k, 0.15 * k - 0.3, 0.02]))
    return R_turn @ np.diag([1.0, -1.0, -1.0]), np.array([0.02 * k - 0.05, 0.01, 0.6])


def project(R, t, fx, fy, cx, cy, X) -> np.ndarray:
    Xc = np.atleast_2d(X) @ np.asarray(R).reshape(3, 3).T + np.asarray(t)
    return np.stack([fx * Xc[:, 0] / Xc[:, 2] + cx, fy * Xc[:, 1] / Xc[:, 2] + cy], -1)


def blob(u: float, v: float) -> np.ndarray:
    """A Gaussian blob centred at continuous pixel coordinates (u, v) (pixel i spans [i, i + 1))."""
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    g = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * 6.0**2))
    return np.repeat((255 * g).astype(np.uint8)[..., None], 3, -1)


def centroid(img: np.ndarray) -> np.ndarray:
    g = img.astype(np.float64)
    yy, xx = np.mgrid[0 : g.shape[0], 0 : g.shape[1]] + 0.5
    return np.array([(g * xx).sum(), (g * yy).sum()]) / g.sum()


@pytest.fixture
def avatar(tmp_path):
    """Work folders of an avatar run: 6 frames (frame 3 not tracked), intrinsics, track, alpha and depth."""
    ctx = make_ctx(tmp_path, mode="avatar", size=256, test_every=2, formats=["likeness-splat", "nerfstudio"])
    frames, tframes = [], []
    depth = ctx.dir("priors") / "depth"
    depth.mkdir()
    for k in range(6):
        R, t = pose(k)
        u, v = project(R, t, F, F, W / 2, H / 2, NOSE)[0]
        write_image(ctx.work / "ingest" / "frames" / frame_name(k), blob(u, v))
        write_image(ctx.work / "matte" / "alpha" / frame_name(k), np.full((H, W), 200, np.uint8))
        np.save(depth / frame_name(k, "npy"), np.ones((H, W), np.float16))
        frames.append({"index": k, "file": frame_name(k), "source_index": k, "time": k / 30, "sharpness": 1.0})
        tframes.append({"index": k, "ok": k != 3, "R_wc": R.ravel().tolist(), "t_wc": t.tolist(),
                        "weights": [0.1 * k, 0.123456789, 0.0],
                        "landmarks2d": project(R, t, F, F, W / 2, H / 2, FACE).tolist()})
    write_json(ctx.work / "ingest" / "frames.json", {"fps": 30, "width": W, "height": H, "source_frames": 6, "frames": frames})
    write_json(ctx.work / "intrinsics" / "intrinsics.json", INTR)
    write_json(ctx.work / "track" / "track.json", {"identity": [0.5, -0.25], "expression_names": EXPR, "frames": tframes})
    return ctx


def test_face_crop_matches_capture_video():
    # Landmarks spanning x 100..200, y 50..250: side 2.1 * 200, centre (150, 150 - 0.12 * side).
    x, y, side = export.face_crop(np.array([[100, 50], [200, 250], [150, 100]]))
    assert side == pytest.approx(420)
    assert x == pytest.approx(150 - 210) and y == pytest.approx(150 - 0.12 * 420 - 210)
    intr = export.crop_intrinsics(1000, 1000, 320, 240, (x, y, side), 512)
    s = 512 / 420
    assert intr == pytest.approx({"fx": 1000 * s, "fy": 1000 * s, "cx": (320 - x) * s, "cy": (240 - y) * s})


def test_likeness_splat_round_trip(avatar):
    summary = export.run(avatar)
    out = avatar.out
    assert summary == {"likeness-splat": 5, "nerfstudio": 5}
    ds = read_json(out / "frames.json")
    assert ds["version"] == 1 and ds["source"] == "tracked" and (ds["width"], ds["height"]) == (256, 256)
    assert ds["expressionNames"] == EXPR and ds["identity"] == [0.5, -0.25]
    assert [f["file"] for f in ds["frames"]] == [frame_name(i) for i in range(5)]
    assert [f["split"] for f in ds["frames"]] == ["train", "test", "train", "test", "train"]
    assert ds["frames"][0]["weights"] == [0.0, 0.12346, 0.0]
    # likeness-splat reads these; source_index is extra (its loader ignores unknown keys)
    assert set(ds["frames"][0]) == {"file", "R_wc", "t_wc", "fx", "fy", "cx", "cy", "weights", "split", "source_index"}

    tracked = [k for k in range(6) if k != 3]
    for f, k in zip(ds["frames"], tracked):
        R, t = pose(k)
        assert np.allclose(f["R_wc"], R.ravel()) and np.allclose(f["t_wc"], t)
        # The nose projected with the exported camera lands where the original projection lands after the crop.
        x, y, side = export.face_crop(project(R, t, F, F, W / 2, H / 2, FACE))
        u, v = project(R, t, F, F, W / 2, H / 2, NOSE)[0]
        expect = (np.array([u, v]) - [x, y]) * 256 / side
        got = project(f["R_wc"], f["t_wc"], f["fx"], f["fy"], f["cx"], f["cy"], NOSE)[0]
        assert np.allclose(got, expect, atol=1e-6)
        # ... and on the exported pixels: the blob drawn at the nose is centred there.
        img = np.asarray(Image.open(out / f["file"]))
        assert img.shape == (256, 256, 4) and img[128, 128, 3] == 200
        assert np.allclose(centroid(img[..., 0]), got, atol=0.3)


def test_nerfstudio_cameras(avatar):
    avatar.cfg["formats"] = ["nerfstudio"]
    export.run(avatar)
    tf = read_json(avatar.out / "transforms.json")
    assert (tf["w"], tf["h"], tf["fl_x"], tf["cx"]) == (W, H, F, W / 2)
    assert tf["depth_kind"] == "relative_inverse"
    assert len(tf["frames"]) == 5 and tf["frames"][3]["file_path"] == "images/000004.png"
    for fr in tf["frames"]:
        k = int(fr["file_path"][-10:-4])
        c2w = np.array(fr["transform_matrix"])
        # OpenGL camera space -> OpenCV (flip y, z), then project: must match the original OpenCV camera.
        Xgl = np.linalg.inv(c2w) @ np.append(NOSE, 1.0)
        Xcv = Xgl[:3] * [1, -1, -1]
        uv = [F * Xcv[0] / Xcv[2] + W / 2, F * Xcv[1] / Xcv[2] + H / 2]
        assert np.allclose(uv, project(*pose(k), F, F, W / 2, H / 2, NOSE)[0])
        assert (avatar.out / fr["mask_path"]).exists() and np.load(avatar.out / fr["depth_file_path"]).dtype == np.float32
    assert np.asarray(Image.open(avatar.out / "images" / "000000.png")).shape == (H, W, 4)


def test_colmap_text(tmp_path):
    ctx = make_ctx(tmp_path, mode="scene", formats=["colmap", "nerfstudio"])
    write_image(ctx.work / "ingest" / "frames" / "000000.png", np.zeros((H, W, 3), np.uint8))
    write_image(ctx.work / "ingest" / "frames" / "000001.png", np.zeros((H, W, 3), np.uint8))
    write_json(ctx.work / "ingest" / "frames.json", {"fps": 30, "width": W, "height": H, "source_frames": 2, "frames": [
        {"index": i, "file": frame_name(i), "source_index": i, "time": 0, "sharpness": 1} for i in range(2)]})
    R, t = pose(2)
    cam = {"model": "SIMPLE_RADIAL", "width": W, "height": H, "fx": F, "fy": F, "cx": 321.0, "cy": 239.0, "k1": -0.01}
    write_json(ctx.work / "cameras" / "cameras.json", {"frames": [
        {"index": 0, "R_wc": np.eye(3).ravel().tolist(), "t_wc": [0, 0, 0]},
        {"index": 1, "R_wc": R.ravel().tolist(), "t_wc": t.tolist()}], "points": "points.npy", "camera": cam})
    np.save(ctx.work / "cameras" / "points.npy", np.array([[1, 2, 3, 255, 0, 10]], np.float32))
    assert export.run(ctx) == {"colmap": 2, "nerfstudio": 2}

    sparse = ctx.out / "sparse" / "0"
    assert (sparse / "cameras.txt").read_text().splitlines()[1] == f"1 SIMPLE_RADIAL {W} {H} 600 321 239 -0.01"
    img_lines = [ln for ln in (sparse / "images.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    vals = img_lines[1].split()
    assert vals[0] == "2" and vals[-2:] == ["1", "000001.png"]
    w, x, y, z, *tv = map(float, vals[1:8])
    Rq = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(Rq, R) and np.allclose(tv, t)
    assert (sparse / "points3D.txt").read_text().splitlines()[1] == "1 1 2 3 255 0 10 0"
    tf = read_json(ctx.out / "transforms.json")
    assert tf["k1"] == -0.01 and "mask_path" not in tf["frames"][0]  # no alpha in this run


def test_likeness_splat_needs_avatar_mode(tmp_path):
    with pytest.raises(ValueError, match="avatar mode"):
        export.run(make_ctx(tmp_path, mode="scene", formats=["likeness-splat"]))


def test_holdout_frames_are_the_test_split_with_face_regions(avatar):
    meta = read_json(avatar.work / "ingest" / "frames.json")
    for f in meta["frames"]:
        f["holdout"] = f["index"] in (1, 4)
    write_json(avatar.work / "ingest" / "frames.json", meta)
    export.run(avatar)
    ds = read_json(avatar.out / "frames.json")
    assert [f["source_index"] for f in ds["frames"] if f["split"] == "test"] == [1, 4]  # not every test_every-th
    ev = read_json(avatar.out / "eval" / "eval.json")
    assert [e["source_index"] for e in ev["frames"]] == [1, 4]
    for e in ev["frames"]:
        face = read_gray(avatar.out / e["face"])
        assert face.shape == (256, 256) and set(np.unique(face)) <= {0, 255} and 0 < (face > 0).mean() < 0.5


def test_face_region_is_the_eroded_hull():
    a = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    pts = np.stack([128 + 60 * np.cos(a), 128 + 60 * np.sin(a)], 1)
    m = export.face_region(pts, 256) > 0
    r = 60 - round(export.EVAL_ERODE * 256)
    assert m[128, 128] and m[128, 128 + r - 2] and not m[128, 128 + r + 2]


def test_full_crop_keeps_the_framing():
    assert export.full_crop(512, 512) == (0.0, 0.0, 512.0)
    assert export.full_crop(1920, 1080) == (420.0, 0.0, 1080.0)


def test_cli_set_overrides(tmp_path):
    from likeness_capture.cli import _parse_run, config_from_args

    a = _parse_run([str(tmp_path / "v.mp4"), "--out", str(tmp_path / "o"), "--set", "drop_blurry=0",
                    "--set", "prompt=auto", "--holdout-tail", "350", "--crop", "full"])
    cfg = config_from_args(a)
    assert cfg["drop_blurry"] == 0 and cfg["prompt"] == "auto" and cfg["holdout_tail"] == 350 and cfg["crop"] == "full"
