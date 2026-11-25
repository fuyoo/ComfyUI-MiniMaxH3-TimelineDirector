"""Guard rails around assembling an oversized finished video.

The finite sampler parks decoded segments on disk and only allocates the
finished batch at the very end, so a plan larger than host RAM used to be
answered by the OOM reaper: the process died, the in-memory run key vanished,
and the spilled frames became unreachable.  These checks pin the behaviour that
replaced it - a readable failure that keeps the spill, or a half-precision
assembly when only float32 would not fit.
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_store():
    spec = importlib.util.spec_from_file_location("_m3td_store_budget", ROOT / "segment_store.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fill(store, key, segments=3, frames=5, height=8, width=6):
    for index in range(segments):
        store.push_images(key, index, torch.rand(frames, height, width, 3))


def testbatch_bytes(store):
    assert store.batch_bytes(2, (4, 5, 3), torch.float32) == 2 * 4 * 5 * 3 * 4
    assert store.batch_bytes(2, (4, 5, 3), torch.float16) == 2 * 4 * 5 * 3 * 2
    print("batch byte estimate: PASS")


def test_downgrade_to_fp16(store):
    key = store.create()
    fill(store, key)
    run = store._runs[key]
    need = store.batch_bytes(run["frames"], run["shape"], torch.float32)
    original = store._available_bytes
    try:
        # Enough for half precision, not for float32 (the guard allows 80%).
        store._available_bytes = lambda: int(need / 1.25)
        merged = store.merge_images(key)
    finally:
        store._available_bytes = original
    assert merged.dtype == torch.float16, merged.dtype
    assert merged.shape[0] == 15, merged.shape
    assert key not in store._runs, "a completed merge should release the store"
    print("downgrade to float16: PASS")


def test_refuse_and_keep_spill(store):
    key = store.create()
    fill(store, key)
    run = store._runs[key]
    need = store.batch_bytes(run["frames"], run["shape"], torch.float32)
    original = store._available_bytes
    try:
        store._available_bytes = lambda: int(need / 100)
        try:
            store.merge_images(key)
        except MemoryError as error:
            message = str(error)
            assert "rescue_segments.py" in message, message
            assert "still on disk" in message, message
        else:
            raise AssertionError("merge should refuse a batch that cannot fit in RAM")
    finally:
        store._available_bytes = original
    assert key in store._runs, "a refused merge must keep the spill reachable"
    assert store.frames(key) == 15
    # The spill is still usable once memory is (pretend) available again.
    merged = store.merge_images(key)
    assert merged.shape[0] == 15
    print("refuse oversized batch, keep spill: PASS")


def test_adopt_after_crash(store):
    key = store.create()
    fill(store, key)
    run = store._runs[key]
    directory = run["directory"]
    if directory is None:
        print("adopt after crash: SKIP (no spill directory)")
        return
    # Simulate the process dying: the files stay, the run record does not.
    del store._runs[key]
    adopted = store.adopt(directory)
    assert store.frames(adopted) == 15
    merged = store.merge_images(adopted)
    assert merged.shape == (15, 8, 6, 3), merged.shape
    assert merged.dtype == torch.float32
    print("adopt spill after crash: PASS")


def main() -> None:
    store = load_store()
    with tempfile.TemporaryDirectory() as scratch:
        # Keep the test spill out of ComfyUI's temp directory.
        store._spill_root = lambda: Path(scratch)
        testbatch_bytes(store)
        test_downgrade_to_fp16(store)
        test_refuse_and_keep_spill(store)
        test_adopt_after_crash(store)
    print("segment store budget: PASS")


if __name__ == "__main__":
    main()
