"""SAM 2.1 speed in MLX at 1024 px: image encoder and full video propagation, ms per frame, float32 vs float16.

Random weights with the facebook/sam2.1-hiera-small (or -tiny) architecture; speed does not depend on the values.
Propagation is timed once the memory bank is full (7 memories + 16 object pointers), and includes the encoder,
memory attention, mask decoder, memory encoder and resizing the mask to the frame.

    uv run python bench/bench_sam2.py [--model small tiny] [--dtypes float32 float16] [--frames 24]
"""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
import numpy as np

from likeness_capture.models.sam2 import Sam2Config, Sam2Video, Sam2VideoModel

BACKBONES = {
    "small": dict(blocks_per_stage=[1, 2, 11, 2], global_attention_blocks=[7, 10, 13]),
    "tiny": dict(blocks_per_stage=[1, 2, 7, 2], global_attention_blocks=[5, 7, 9]),
}
DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}


def encoder_ms(model: Sam2VideoModel, dtype: mx.Dtype, iters: int) -> float:
    """Median ms of get_image_features on a (1, 1024, 1024, 3) input, after two warm-up runs."""
    x = mx.random.normal((1, 1024, 1024, 3)).astype(dtype)
    for _ in range(2):
        mx.eval(model.get_image_features(x))
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(model.get_image_features(x))
        times.append((time.perf_counter() - t0) * 1e3)
    return sorted(times)[len(times) // 2]


def propagate_ms(model: Sam2VideoModel, n_frames: int) -> float:
    """Median ms per tracked frame over the frames after the memory bank has filled (frame 16 onwards)."""
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (1024, 1024, 3), np.uint8) for _ in range(n_frames)]
    sam = Sam2Video(model)
    sam.init(frames)
    sam.add_prompt(0, points=[[512, 512]])
    times, t0 = [], time.perf_counter()
    for t, _ in sam.propagate():
        now = time.perf_counter()
        if t >= 16:
            times.append((now - t0) * 1e3)
        t0 = now
    return sorted(times)[len(times) // 2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", nargs="+", default=["small"], choices=list(BACKBONES))
    p.add_argument("--dtypes", nargs="+", default=["float32", "float16"])
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--iters", type=int, default=10)
    a = p.parse_args()
    print(f"SAM 2.1 at 1024 px, {mx.device_info()['device_name']}, mlx {mx.__version__}")
    for name in a.model:
        cfg = Sam2Config.from_dict({"vision_config": {"backbone_config": BACKBONES[name]}})
        model = Sam2VideoModel(cfg)
        for dtype in a.dtypes:
            model.set_dtype(DTYPES[dtype])
            mx.reset_peak_memory()
            enc = encoder_ms(model, DTYPES[dtype], a.iters)
            prop = propagate_ms(model, a.frames)
            print(f"  hiera-{name:5s} {dtype:8s} encoder {enc:7.1f} ms/frame   propagate {prop:7.1f} ms/frame"
                  f"   peak {mx.get_peak_memory() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
