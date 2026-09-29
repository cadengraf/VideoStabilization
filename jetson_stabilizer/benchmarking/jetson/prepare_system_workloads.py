"""Create controlled resolution variants of one prerecorded system workload."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2


TARGETS = (("480p", 854, 480), ("720p", 1280, 720), ("1080p", 1920, 1080))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def render(input_path: Path, output_path: Path, size: tuple[int, int]) -> dict[str, object]:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open workload: {input_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create workload: {output_path}")
    frames = 0
    started = perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            resized = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
            writer.write(resized)
            frames += 1
    finally:
        writer.release()
        capture.release()
    if not frames:
        raise RuntimeError(f"Workload contains no frames: {input_path}")
    return {
        "path": str(output_path.resolve()),
        "width": size[0],
        "height": size[1],
        "fps": fps,
        "frames": frames,
        "render_seconds": perf_counter() - started,
    }


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input workload does not exist: {input_path}")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    workloads = []
    for label, width, height in TARGETS:
        output = output_dir / f"{label}.mp4"
        if output.is_file():
            capture = cv2.VideoCapture(str(output))
            valid = (
                capture.isOpened()
                and round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == width
                and round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == height
                and round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
            )
            capture.release()
            if valid:
                workloads.append(
                    {"label": label, "path": str(output), "width": width, "height": height}
                )
                continue
        print(f"Preparing controlled {label} workload...", flush=True)
        workloads.append({"label": label, **render(input_path, output, (width, height))})
    metadata = {
        "source": str(input_path),
        "source_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "method": "Bilinear scaling of one real MotionStab clip for controlled systems testing",
        "warning": "Resolution variants are controlled upscales, not native-resolution quality data.",
        "workloads": workloads,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared system workloads: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
