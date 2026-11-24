"""Hold decoded long-video segments outside ComfyUI's execution cache.

The finite sampler used to merge every segment into the frames of all previous
segments *inside* the graph: each ``MiniMaxH3FiniteSegmentFinalize`` node took
the previous merged batch and returned ``cat(previous, this_segment)``. ComfyUI
keeps every node output alive until the prompt finishes, so a plan with N
segments pinned ``N * (N + 1) / 2`` frame batches in host RAM - the last node
alone held the whole video.  On a 1280x720 plan that is ~11 MB per frame, so a
four-segment 736-frame render peaked at ~36 GB and longer plans ran the machine
out of memory long before the last segment finished.

Segments are now decoded one at a time, trimmed, written to ComfyUI's temporary
directory (float16, so the spill is half the size of the live frames), and
merged once at the very end into a single preallocated batch.  Peak host memory
drops from quadratic to roughly one copy of the finished video plus one segment.

Anything that cannot be written to disk stays in memory as a float16 tensor, so
a read-only or full temporary directory only costs memory, never correctness.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import torch

SPILL_ROOT = "minimax_h3_finite_segments"

# A crashed or cancelled run leaves its spill behind. Runs older than this are
# removed the next time a new one starts, matching the archive cleanup used by
# the temporary segment-video sampler.
_TTL_SECONDS = 12 * 60 * 60
_MAX_RUNS = 4

_CHUNK_DTYPE = torch.float16

# key -> {"created", "directory", "chunks": {index: path|tensor}, "frames", "shape"}
_runs: dict[str, dict] = {}


def _chunk_dtype() -> torch.dtype:
    if os.environ.get("H3_SEGMENT_STORE_FP32") == "1":
        return torch.float32
    return _CHUNK_DTYPE


def _merged_dtype() -> torch.dtype:
    """Output dtype of the assembled batch.

    ``H3_MERGED_FP16=1`` keeps the finished video in half precision: the values
    are 8-bit video frames, so the halved footprint is invisible after encoding.
    """

    if os.environ.get("H3_MERGED_FP16") == "1":
        return torch.float16
    return torch.float32


def _spill_root() -> Path | None:
    try:
        import folder_paths

        base = Path(folder_paths.get_temp_directory())
    except Exception:
        base = Path(tempfile.gettempdir())
    try:
        root = base / SPILL_ROOT
        root.mkdir(parents=True, exist_ok=True)
        return root
    except OSError:
        return None


def _run(key) -> dict:
    run = _runs.get(str(key))
    if run is None:
        raise ValueError(
            "The long-video segment store is missing. Queue the prompt again instead of "
            "re-running a single node."
        )
    return run


def _drop(key) -> None:
    run = _runs.pop(str(key), None)
    if run is None:
        return
    directory = run.get("directory")
    if directory is not None:
        shutil.rmtree(directory, ignore_errors=True)


def _purge_stale() -> None:
    cutoff = time.time() - _TTL_SECONDS
    for key in [key for key, run in _runs.items() if run.get("created", 0) < cutoff]:
        _drop(key)
    while len(_runs) >= _MAX_RUNS:
        oldest = min(_runs, key=lambda key: _runs[key].get("created", 0))
        _drop(oldest)
    root = _spill_root()
    if root is None:
        return
    for path in root.iterdir():
        if path.is_dir() and path.name not in _runs:
            try:
                if path.stat().st_mtime < cutoff:
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                continue


def create() -> str:
    """Start a new segment store and return its key."""

    _purge_stale()
    key = uuid.uuid4().hex
    run = {"created": time.time(), "directory": None, "chunks": {}, "frames": 0, "shape": None}
    root = _spill_root()
    if root is not None:
        directory = root / key
        try:
            directory.mkdir()
            run["directory"] = directory
        except OSError:
            run["directory"] = None
    _runs[key] = run
    return key


def _to_cpu_chunk(images: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    chunk = images.detach()
    if chunk.device.type != "cpu" or chunk.dtype != dtype:
        chunk = chunk.to(device="cpu", dtype=dtype)
    # A slice of a larger decode result is contiguous but still owns the whole
    # buffer, which would keep the full-resolution frames alive.
    if chunk.untyped_storage().nbytes() != chunk.numel() * chunk.element_size():
        chunk = chunk.clone()
    return chunk


def push_images(key, index, images: torch.Tensor) -> int:
    """Store one trimmed segment and return how many frames it contributed."""

    run = _run(key)
    chunk = _to_cpu_chunk(images, _chunk_dtype())
    if chunk.ndim != 4:
        raise ValueError(f"A segment batch must be [frames, height, width, channels]; got {tuple(chunk.shape)}")
    if run["shape"] is None:
        run["shape"] = tuple(chunk.shape[1:])
    elif tuple(chunk.shape[1:]) != run["shape"]:
        raise ValueError(
            f"Segment frame size {tuple(chunk.shape[1:])} does not match {run['shape']}; "
            "every window must generate at the same size"
        )
    position = int(index)
    directory = run.get("directory")
    stored = int(chunk.shape[0])
    if directory is not None:
        path = Path(directory) / f"segment_{position:04d}.pt"
        try:
            torch.save(chunk, path)
            run["chunks"][position] = path
        except OSError:
            run["chunks"][position] = chunk
    else:
        run["chunks"][position] = chunk
    run["frames"] += stored
    return stored


def _load_chunk(entry):
    if isinstance(entry, Path):
        return torch.load(entry, map_location="cpu", weights_only=True)
    return entry


def frames(key) -> int:
    """Frames already stored, without touching the payload."""

    return int(_run(key)["frames"])


def merge_images(key, limit: int = 0) -> torch.Tensor:
    """Concatenate every stored segment into one batch, then release the store."""

    run = _run(key)
    total = int(run["frames"])
    if limit and int(limit) > 0:
        total = min(total, int(limit))
    if total < 1:
        raise ValueError("No long-video segments were stored before the final assembly")
    shape = run["shape"]
    if shape is None:
        raise ValueError("The long-video segment store has no frame size")
    output = torch.empty((total, *shape), dtype=_merged_dtype())
    position = 0
    for index in sorted(run["chunks"]):
        if position >= total:
            break
        chunk = _load_chunk(run["chunks"][index])
        take = min(int(chunk.shape[0]), total - position)
        output[position:position + take] = chunk[:take].to(output.dtype)
        position += take
        del chunk
    if position < total:
        _drop(key)
        raise ValueError(
            f"The segment store held only {position} of {total} frames; "
            "one or more segments did not finish"
        )
    _drop(key)
    return output
