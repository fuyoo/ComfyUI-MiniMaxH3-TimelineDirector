"""Compare the assembled-frame footprint of the old and new merge strategies.

ComfyUI keeps every executed node's output until the prompt finishes, so the
previous long-video graph - where each segment returned ``cat(previous, this)`` -
pinned every intermediate merged batch at once.  This script reproduces both
strategies with the same synthetic frames and reports host RSS after each
segment, so the difference can be checked without waiting for a real render.

Usage (inside ComfyUI's environment):

    python tests/measure_segment_memory.py [segments] [frames] [height] [width]

Defaults match a four-window 1280x720 plan: 4 segments x 192 frames.
"""

from __future__ import annotations

import gc
import sys

import torch


def rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return float("nan")


def frame_cost_mb(frames: int, height: int, width: int) -> float:
    return frames * height * width * 3 * 4 / (1024.0 * 1024.0)


def old_strategy(segments, frames, height, width, cache):
    """Each node returns the frames of every segment so far."""

    merged = None
    for index in range(segments):
        chunk = torch.rand(frames, height, width, 3)
        merged = chunk if merged is None else torch.cat((merged, chunk), dim=0)
        cache.append(merged)
        print(f"  segment {index + 1}/{segments}: retained {frame_cost_mb(merged.shape[0], height, width):7.2f} MB"
              f"   rss {rss_mb():7.1f} MB")
        del chunk
        gc.collect()


def _load_store():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "segment_store.py"
    spec = importlib.util.spec_from_file_location("_m3td_segment_store", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def new_strategy(segments, frames, height, width, cache):
    """Each node stores its own frames; one node assembles them at the end."""

    segment_store = _load_store()

    key = segment_store.create()
    for index in range(segments):
        chunk = torch.rand(frames, height, width, 3)
        segment_store.push_images(key, index, chunk)
        del chunk
        gc.collect()
        print(f"  segment {index + 1}/{segments}: stored    {frame_cost_mb(frames, height, width) / 2:7.2f} MB"
              f"   rss {rss_mb():7.1f} MB")
    before = rss_mb()
    merged = segment_store.merge_images(key)
    cache.append(merged)
    print(f"  assembled {tuple(merged.shape)}: rss {before:.1f} -> {rss_mb():.1f} MB")


def main() -> None:
    segments = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 192
    height = int(sys.argv[3]) if len(sys.argv) > 3 else 720
    width = int(sys.argv[4]) if len(sys.argv) > 4 else 1280
    print(f"{segments} segments x {frames} frames at {width}x{height} "
          f"({frame_cost_mb(frames, height, width):.2f} MB per segment in float32)")
    print(f"baseline rss {rss_mb():.1f} MB")

    cache: list = []
    print("old: cat chain (one merged tensor per node, all cached)")
    old_strategy(segments, frames, height, width, cache)
    peak_old = rss_mb()
    cache.clear()
    del cache
    gc.collect()
    print(f"old peak rss {peak_old:.1f} MB")

    cache = []
    print("new: per-segment store + one assembly")
    new_strategy(segments, frames, height, width, cache)
    peak_new = rss_mb()
    print(f"new peak rss {peak_new:.1f} MB")
    print(f"ratio {peak_old / max(peak_new, 1e-9):.2f}x")


if __name__ == "__main__":
    main()
