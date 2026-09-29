"""One frame stream through the common output pipeline for causal comparisons."""

from __future__ import annotations

import subprocess

import cv2

from jetson_stabilizer import Stabilizer
from jetson_stabilizer.benchmarking.jetson.provenance import write_json

FILTER = "deshake=rx=16:ry=16:edge=mirror:blocksize=8:contrast=125:search=exhaustive"
METHODS = ("selected", "deshake", "identity")


def output_command(source_fps, width, height, method, mode, output):
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "2",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(source_fps),
        "-i",
        "pipe:0",
        "-an",
        "-filter_threads",
        "2",
        "-vf",
        "format=yuv420p," + (FILTER if method == "deshake" else "null"),
        *(
            [
                "-c:v",
                "mpeg4",
                "-q:v",
                "3",
                "-bf",
                "0",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                str(output),
            ]
            if mode == "encoded"
            else ["-f", "null", "-"]
        ),
    ]


def worker(args):
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(args.input))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps <= 0 or (width, height) != (1280, 720):
        raise RuntimeError("Expected the existing 1280x720 benchmark workload")
    stab = (
        Stabilizer(
            args.bundle / "source/frozen_profiles/selected.yaml", foreground_guard=False
        )
        if args.method == "selected"
        else None
    )
    cmd = output_command(fps, width, height, args.method, args.mode, args.output)
    frames = 0
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        while not args.limit or frames < args.limit:
            ok, frame = cap.read()
            if not ok:
                break
            if stab is not None:
                frame = stab.process(frame, timestamp=frames / fps)
            pipe.stdin.write(frame.tobytes())
            frames += 1
        pipe.stdin.close()
        if pipe.wait(timeout=120):
            raise RuntimeError("FFmpeg output failed")
    finally:
        cap.release()
        if pipe.poll() is None:
            pipe.kill()
            pipe.wait()
    if frames != min(expected, args.limit or expected) or frames == 0:
        raise RuntimeError("Input frame count mismatch")
    if args.mode == "encoded":
        check = cv2.VideoCapture(str(args.output))
        actual = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
        check.release()
        if actual != frames:
            raise RuntimeError("Encoded output frame count mismatch")
    write_json(
        args.output.with_suffix(".json"), {"frames": frames, "fps": fps, "command": cmd}
    )
