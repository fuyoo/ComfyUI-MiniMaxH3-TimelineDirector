#!/usr/bin/env python
"""Encode a spilled long-video segment directory straight to mp4.

The finite sampler decodes one segment at a time and parks it as
``temp/minimax_h3_finite_segments/<key>/segment_NNNN.pt`` (float16).  Assembly
happens once at the very end and needs the whole finished video in RAM, so a
plan whose finished batch is larger than host memory is killed by the OOM
reaper - and because the run key only lived in the dead process, the spill can
no longer be reached from ComfyUI even though the frames are still on disk.

This script reads those files one segment at a time and pipes them into ffmpeg,
so peak RAM stays at "one segment" no matter how long the render is.  It never
touches the spill, so a bad run costs nothing.

    python tools/rescue_segments.py <spill_dir> [output.mp4] [fps]

The audio track is *not* recoverable this way: waveforms only ever existed in
the process that died.  Re-run the audio side separately, or accept a silent
master.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def encode(source: Path, output: Path, fps: int, crf: str, preset: str) -> int:
    files = sorted(source.glob("segment_*.pt"))
    if not files:
        raise SystemExit(f"No segment_*.pt under {source}")

    probe = torch.load(files[0], map_location="cpu", weights_only=True, mmap=True)
    if probe.ndim != 4:
        raise SystemExit(f"{files[0]} is not a [frames, height, width, channels] batch")
    height, width = int(probe.shape[1]), int(probe.shape[2])
    del probe

    command = [
        _ffmpeg(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", preset, "-crf", crf,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ]
    print(f"segments={len(files)} {width}x{height}@{fps} -> {output}", flush=True)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    chunk_frames = 8
    scale = None
    written = 0
    started = time.time()
    for item in files:
        batch = torch.load(item, map_location="cpu", weights_only=True, mmap=True)
        if scale is None:
            # H3 decodes to 0..1 floats; guard against a 0..255 batch anyway.
            scale = 1.0 if float(batch[0].max()) <= 1.5 else 1.0 / 255.0
            print(f"input scale {scale}", flush=True)
        for start in range(0, int(batch.shape[0]), chunk_frames):
            block = batch[start:start + chunk_frames]
            if scale != 1.0:
                block = block * scale
            frame_bytes = block.clamp(0, 1).float().mul(255).round().to(torch.uint8)
            process.stdin.write(frame_bytes.contiguous().numpy().tobytes())
            written += int(block.shape[0])
            del block, frame_bytes
        del batch
        print(f"{item.name} frames={written} elapsed={time.time() - started:.0f}s", flush=True)

    process.stdin.close()
    code = process.wait()
    seconds = written / max(1, fps)
    print(f"ffmpeg={code} frames={written} duration={seconds:.2f}s file={output}", flush=True)
    if code != 0:
        raise SystemExit(f"ffmpeg exited with {code}")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Encode spilled H3 segments to mp4")
    parser.add_argument("spill_dir", help="temp/minimax_h3_finite_segments/<key>")
    parser.add_argument("output", nargs="?", help="output mp4 (defaults next to the spill)")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--crf", default="16")
    parser.add_argument("--preset", default="veryfast")
    args = parser.parse_args()

    source = Path(args.spill_dir).expanduser()
    if not source.is_dir():
        raise SystemExit(f"{source} is not a directory")
    output = Path(args.output).expanduser() if args.output else source / "rescue.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    encode(source, output, args.fps, args.crf, args.preset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
