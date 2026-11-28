"""Depth Anything V2 Small inference speed in MLX: ms per image at ~512 and ~1024 px, float32 vs float16.

Random weights with the Depth-Anything-V2-Small-hf architecture (speed does not depend on the values).
The model needs sides that are multiples of 14, so 512 and 1024 run as 518 and 1022.

    uv run python bench/bench_depth.py [--sizes 512 1024] [--dtypes float32 float16] [--iters 10]
"""

from __future__ import annotations

import argparse
import time

import mlx.core as mx

from likeness_capture.models.common import to_dtype
from likeness_capture.models.depth_anything import DEPTH_ANYTHING_V2_SMALL_CONFIG, DepthAnythingForDepthEstimation


def bench(model, size: int, dtype: mx.Dtype, iters: int) -> float:
    """Median ms per (1, side, side, 3) image, side = size rounded to a multiple of 14, after two warm-ups."""
    side = round(size / 14) * 14
    x = mx.random.normal((1, side, side, 3)).astype(dtype)
    for _ in range(2):
        mx.eval(model(x))
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(model(x))
        times.append((time.perf_counter() - t0) * 1e3)
    return sorted(times)[len(times) // 2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sizes", type=int, nargs="+", default=[512, 1024])
    p.add_argument("--dtypes", nargs="+", default=["float32", "float16"])
    p.add_argument("--iters", type=int, default=10)
    a = p.parse_args()
    model = DepthAnythingForDepthEstimation(DEPTH_ANYTHING_V2_SMALL_CONFIG)
    print(f"Depth Anything V2 Small, {mx.device_info()['device_name']}, mlx {mx.__version__}")
    for dtype in a.dtypes:
        model.set_dtype(to_dtype(dtype))
        for size in a.sizes:
            mx.reset_peak_memory()
            ms = bench(model, size, to_dtype(dtype), a.iters)
            print(f"  {dtype:8s} {round(size / 14) * 14:5d} px  {ms:8.1f} ms/image  peak {mx.get_peak_memory() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
