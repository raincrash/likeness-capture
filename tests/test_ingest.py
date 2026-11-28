import numpy as np
import pytest
from conftest import BLURRED, DUPLICATES, VIDEO_FRAMES, VIDEO_SIZE, make_ctx, video_frame

from likeness_capture.core.artifacts import read_json, read_rgb, write_image
from likeness_capture.stages import ingest


def test_probe(synthetic_video):
    info = ingest.probe_video(synthetic_video)
    assert (info["width"], info["height"]) == VIDEO_SIZE
    assert abs(info["fps"] - 24.0) < 1e-6


def test_target_size():
    assert ingest.target_size(1920, 1080, 960) == (960, 540)
    assert ingest.target_size(640, 480, 1920) == (640, 480)
    assert ingest.target_size(1080, 1920, 1000) == (562, 1000)


def test_video_filters_blur_and_duplicates(synthetic_video, tmp_path):
    ctx = make_ctx(tmp_path, synthetic_video, mode="scene", holdout=0, max_side=160, stride=1, max_frames=1000,
                   drop_blurry=len(BLURRED) / VIDEO_FRAMES, dedupe=0.985)
    summary = ingest.run(ctx)
    meta = read_json(ctx.work / "ingest" / "frames.json")
    kept = [f["source_index"] for f in meta["frames"]]

    assert summary["source_frames"] == VIDEO_FRAMES
    assert summary["dropped_blurry"] == len(BLURRED)
    assert not set(BLURRED) & set(kept)
    assert not set(DUPLICATES) & set(kept) and 10 in kept
    assert summary["kept"] == VIDEO_FRAMES - len(BLURRED) - len(DUPLICATES)
    assert (meta["width"], meta["height"]) == (160, 120)
    assert [f["file"] for f in meta["frames"]] == [f"{i:06d}.png" for i in range(len(kept))]
    assert abs(meta["frames"][1]["time"] - kept[1] / 24.0) < 1e-5

    # Written frames are the (downscaled) source frames, in order.
    img = read_rgb(ctx.work / "ingest" / "frames" / "000003.png")
    assert img.shape == (120, 160, 3)
    ref = video_frame(kept[3]).reshape(120, 2, 160, 2, 3).mean((1, 3))
    assert np.abs(img.astype(float) - ref).mean() < 6


def test_stride_and_max_frames(synthetic_video, tmp_path):
    ctx = make_ctx(tmp_path, synthetic_video, mode="scene", holdout=0, max_side=320, stride=2, max_frames=5, drop_blurry=0.0, dedupe=1.0)
    summary = ingest.run(ctx)
    kept = [f["source_index"] for f in read_json(ctx.work / "ingest" / "frames.json")["frames"]]
    assert summary["after_stride"] == VIDEO_FRAMES // 2
    assert len(kept) == 5 and all(i % 2 == 0 for i in kept)
    assert kept[0] == 0 and kept[-1] == VIDEO_FRAMES - 2  # spread evenly over the whole clip


def test_image_folder(tmp_path):
    src = tmp_path / "imgs"
    for i in (2, 0, 1):  # written out of order: ingest sorts by name
        write_image(src / f"img_{i}.png", np.full((50, 80, 3), 40 * i, np.uint8))
    ctx = make_ctx(tmp_path, src, mode="scene", holdout=0, max_side=40, drop_blurry=0.0, dedupe=1.0)
    ingest.run(ctx)
    meta = read_json(ctx.work / "ingest" / "frames.json")
    assert (meta["width"], meta["height"]) == (40, 25)
    vals = [read_rgb(ctx.work / "ingest" / "frames" / f["file"])[0, 0, 0] for f in meta["frames"]]
    assert vals == [0, 40, 80]


class _FakeDetector:
    """Stands in for MediaPipe: frames 0-1 have no face, then a face that is still for frames 2-5, opens its mouth
    at frame 6 (expression only), and moves 20% of its size at frame 8 (landmarks only)."""

    def __init__(self):
        self.calls = 0

    def detect(self, rgb, t_ms):
        from likeness_capture.ict.mediapipe_face import FaceDetection

        i = self.calls
        self.calls += 1
        if i < 2:
            return None
        a = np.linspace(0, 2 * np.pi, 478)
        x = 0.5 + 0.1 * np.cos(a) + (0.02 if i >= 8 else 0.0)
        y = 0.5 + 0.1 * np.sin(a)
        blends = {"jawOpen": 0.6 if i >= 6 else 0.0, "eyeBlinkLeft": 0.0}
        return FaceDetection(np.stack([x, y, np.zeros_like(x)], 1), blends)

    def close(self):
        pass


def test_avatar_mode_selects_by_face(tmp_path, synthetic_video, monkeypatch):
    from likeness_capture.stages import ingest

    monkeypatch.setattr(ingest, "_face_detector", lambda ctx: _FakeDetector())
    ctx = make_ctx(tmp_path, synthetic_video, max_side=160, stride=1, max_frames=1000, drop_blurry=0.0, holdout=0)
    summary = ingest.run(ctx)
    kept = [f["source_index"] for f in read_json(ctx.work / "ingest" / "frames.json")["frames"]]
    assert summary["selection"] == "face" and summary["dropped_no_face"] == 2
    assert kept[:3] == [2, 6, 8]  # first face, the mouth opening, the head move; still frames 3-5 are duplicates


def test_face_change_is_relative_to_face_size():
    from likeness_capture.stages.ingest import face_change

    a = np.random.default_rng(0).uniform(0, 100, (478, 2))
    assert face_change(a, a + [1.0, 0.0]) == pytest.approx(1.0 / np.ptp(a, axis=0).max())


def test_holdout_frames_are_fixed_and_guarded(tmp_path, synthetic_video, monkeypatch):
    """Held-out frames are spread over the face frames after the skip window, bypass selection, and training
    never uses a frame within the guard window of one. The choice doesn't depend on the training selection."""
    from likeness_capture.stages import ingest

    held_sets = []
    for face_select in (True, False):
        monkeypatch.setattr(ingest, "_face_detector", lambda ctx: _FakeDetector())
        ctx = make_ctx(tmp_path / str(face_select), synthetic_video, max_side=160, stride=1, max_frames=1000,
                       drop_blurry=0.0, holdout=4, holdout_skip=0.5, holdout_guard=0.1, face_select=face_select)
        summary = ingest.run(ctx)
        frames = read_json(ctx.work / "ingest" / "frames.json")["frames"]
        held = [f["time"] for f in frames if f["holdout"]]
        train = [f["time"] for f in frames if not f["holdout"]]
        # A 2 s clip: the 0.5 s skip and 0.1 s guards shrink to cover at most a quarter of it.
        guard, skip = ingest.folder_windows(VIDEO_FRAMES / 24, 4, 0.1, 0.5)
        assert guard < 0.1 and skip < 0.5
        assert summary["holdout"] == len(held) == 4 and min(held) >= skip
        assert all(abs(t - h) > guard for t in train for h in held)
        held_sets.append(held)
    assert held_sets[0] == held_sets[1]


def test_holdout_positions():
    times = np.arange(10) / 2.0  # 0, 0.5, ..., 4.5 s
    eligible = np.ones(10, bool)
    eligible[9] = False
    assert ingest.holdout_positions(times, eligible, 3, skip_s=1.0).tolist() == [2, 5, 8]
    assert ingest.holdout_positions(times, eligible, 0, skip_s=0.0).tolist() == []


def test_holdout_tail_is_the_end_of_the_clip(tmp_path, synthetic_video, monkeypatch):
    from likeness_capture.stages import ingest

    monkeypatch.setattr(ingest, "_face_detector", lambda ctx: _FakeDetector())
    ctx = make_ctx(tmp_path, synthetic_video, max_side=160, stride=1, max_frames=1000, drop_blurry=0.0,
                   holdout_tail=10)
    summary = ingest.run(ctx)
    frames = read_json(ctx.work / "ingest" / "frames.json")["frames"]
    held = [f["source_index"] for f in frames if f["holdout"]]
    train = [f["source_index"] for f in frames if not f["holdout"]]
    assert held == list(range(VIDEO_FRAMES - 10, VIDEO_FRAMES)) and summary["holdout"] == 10
    assert max(train) < VIDEO_FRAMES - 10


def test_image_folder_of_mixed_sizes_is_refused(tmp_path):
    src = tmp_path / "imgs"
    write_image(src / "a.png", np.zeros((50, 80, 3), np.uint8))
    write_image(src / "b.png", np.zeros((80, 50, 3), np.uint8))
    with pytest.raises(ValueError, match=r"b.png is 50x80 but a.png is 80x50"):
        ingest.run(make_ctx(tmp_path, src, mode="scene", holdout=0))


def test_unreadable_first_image(tmp_path):
    src = tmp_path / "imgs"
    src.mkdir()
    (src / "a.png").write_bytes(b"not a png")
    with pytest.raises(ValueError, match="cannot read image .*a.png"):
        ingest.Source(src, 100)


def test_photo_folder_with_default_holdout_keeps_most_frames_for_training(tmp_path):
    """100 photos with the defaults: a tenth are held out and the windows shrink, so most still train."""
    from likeness_capture.cli import DEFAULTS

    src = tmp_path / "imgs"
    rng = np.random.default_rng(0)
    for i in range(100):
        write_image(src / f"{i:03d}.png", rng.integers(0, 255, (24, 32, 3), np.uint8))
    ctx = make_ctx(tmp_path, src, mode="scene")
    summary = ingest.run(ctx)
    assert summary["holdout"] == 100 // ingest.HOLDOUT_FRACTION == 10 < DEFAULTS["holdout"]
    assert summary["kept"] >= 75  # 90 not held out, less the blurriest 10%
    guard, skip = ingest.folder_windows(100 / ingest.FOLDER_FPS, 30, DEFAULTS["holdout_guard"],
                                        DEFAULTS["holdout_skip"])
    assert skip + 2 * 30 * guard == pytest.approx(ingest.FOLDER_WINDOWS * 100 / ingest.FOLDER_FPS)
    # A long folder keeps the video windows.
    assert ingest.folder_windows(10_000 / ingest.FOLDER_FPS, 30, 0.2, 2.0) == (0.2, 2.0)


def test_ffmpeg_failure_keeps_its_message(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\0" * 1000)
    with pytest.raises(RuntimeError, match=r"ffmpeg failed on .*bad.mp4 \(exit \d+\): \S"):
        list(ingest._video_frames(bad, (16, 16)))
