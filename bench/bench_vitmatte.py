"""ViTMatte-small inference speed in MLX: ms per image at 512 and 1024 px, float32 vs float16.

Random weights with the hustvl/vitmatte-small-composition-1k architecture (speed does not depend on the values).

    uv run python bench/bench_vitmatte.py [--sizes 512 1024] [--dtypes float32 float16] [--iters 10]
"""

from __future__ import annotations

import argparse
import time

import mlx.core as mx

from likeness_capture.models.common import to_dtype
from likeness_capture.models.vitmatte import VITMATTE_SMALL_CONFIG, VitMatteForImageMatting


def bench(model, size: int, dtype: mx.Dtype, iters: int) -> float:
    """Median ms per (1, size, size, 4) image, after two warm-up runs."""
    x = mx.random.normal((1, size, size, 4)).astype(dtype)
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
    model = VitMatteForImageMatting(VITMATTE_SMALL_CONFIG)
    print(f"ViTMatte-small, {mx.device_info()['device_name']}, mlx {mx.__version__}")
    for dtype in a.dtypes:
        model.set_dtype(to_dtype(dtype))
        for size in a.sizes:
            mx.reset_peak_memory()
            ms = bench(model, size, to_dtype(dtype), a.iters)
            print(f"  {dtype:8s} {size:5d} px  {ms:8.1f} ms/image  peak {mx.get_peak_memory() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
