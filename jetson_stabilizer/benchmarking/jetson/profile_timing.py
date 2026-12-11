"""Per-frame compute time of installed profiles on the device it runs on.

Frames are decoded into memory first, so decode and capture are excluded; the
figure is the stabilizer's own compute per frame through the public
``Stabilizer`` API (each profile's foreground-guard setting applies). Prints
one JSON line per profile and repeat. Example (Jetson or Pi):

    python -m jetson_stabilizer.benchmarking.jetson.profile_timing input.mp4 \
        --profile jetson --profile zero_delay_wide --profile pi_zero \
        --width 854 --height 480 --repeats 3 > timing.jsonl

Pin to one core with ``taskset -c 0`` for a single-core figure. A ``fps``
value is 1000 / median_ms (compute only, not camera-to-display).
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import cv2
import numpy as np

from ...api import Stabilizer


def read_frames(path: str, count: int, size: tuple[int, int] | None) -> list[np.ndarray]:
    capture = cv2.VideoCapture(path)
    frames = []
    while len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        if size is not None and (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        frames.append(frame)
    capture.release()
    if len(frames) < 2:
        raise SystemExit(f"could not read frames from {path}")
    return frames


def time_profile(profile: str, frames: list[np.ndarray], warmup: int, threads: int | None) -> dict:
    overrides = {"runtime.cv_threads": threads} if threads is not None else None
    stabilizer = Stabilizer(profile=profile, overrides=overrides)
    total, motion, warp = [], [], []
    for index, frame in enumerate(frames):
        start = time.perf_counter()
        result = stabilizer.process_result(frame, 1.0 / 30.0)
        elapsed = (time.perf_counter() - start) * 1000.0
        if index >= warmup and result is not None:
            total.append(elapsed)
            motion.append(result.motion_ms)
            warp.append(result.warp_ms)
    t = np.asarray(total)
    return {
        "profile": profile,
        "frames": int(len(t)),
        "median_ms": round(float(np.median(t)), 3),
        "p95_ms": round(float(np.percentile(t, 95)), 3),
        "mean_ms": round(float(t.mean()), 3),
        "fps": round(1000.0 / float(np.median(t)), 1),
        "motion_median_ms": round(float(np.median(motion)), 3),
        "warp_median_ms": round(float(np.median(warp)), 3),
        "guard": bool(stabilizer.foreground_guard),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video")
    parser.add_argument("--profile", action="append", help="installed profile; repeatable (default: jetson)")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--threads", type=int, help="override runtime.cv_threads")
    args = parser.parse_args()
    if (args.width is None) != (args.height is None):
        parser.error("--width and --height go together")
    size = (args.width, args.height) if args.width else None
    frames = read_frames(args.video, args.frames + args.warmup, size)
    host = {"machine": platform.machine(), "node": platform.node(), "opencv": cv2.__version__,
            "size": f"{frames[0].shape[1]}x{frames[0].shape[0]}"}
    for repeat in range(args.repeats):
        for profile in args.profile or ["jetson"]:
            row = time_profile(profile, frames, args.warmup, args.threads)
            print(json.dumps({**row, "repeat": repeat, **host}), flush=True)


if __name__ == "__main__":
    main()
