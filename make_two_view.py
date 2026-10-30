"""Make a clean two-panel PowerPoint video from an evaluated video pair.

Defaults to the original and selected stabilized Regular videos used in the
four-panel Regular comparison. Run this script yourself with
``python make_two_view.py``; it does not stabilize the video again.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_METRICS = (
    ROOT / "results" / "ablations" / "quickrotation-v2" / "fixed_zoom"
    / "metrics" / "per_video.csv"
)
COMPARISON_MANIFEST = ROOT / "results" / "visual_comparisons" / "manifest.json"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=("regular", "dataset"), default="regular",
                        help="regular uses the two source videos from Regular-comparison.mp4")
    parser.add_argument("--clip", default="QuickRotation/39", help="video ID in the metrics CSV")
    parser.add_argument("--metrics-csv", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--panel-width", type=int, default=640)
    return parser.parse_args()


def selected_pair(metrics_csv: Path, clip: str) -> tuple[Path, Path]:
    if not metrics_csv.is_file():
        raise SystemExit(f"Metrics CSV not found: {metrics_csv}")
    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        matches = [row for row in csv.DictReader(handle) if row["id"] == clip]
    if len(matches) != 1 or matches[0].get("status") != "ok":
        raise SystemExit(f"No successful result for {clip!r} in {metrics_csv}")
    original = Path(matches[0]["input"]).expanduser().resolve()
    stabilized = Path(matches[0]["output"]).expanduser().resolve()
    for video in (original, stabilized):
        if not video.is_file():
            raise SystemExit(f"Video not found: {video}")
    return original, stabilized


def regular_pair() -> tuple[Path, Path]:
    if not COMPARISON_MANIFEST.is_file():
        raise SystemExit(f"Comparison manifest not found: {COMPARISON_MANIFEST}")
    with COMPARISON_MANIFEST.open(encoding="utf-8") as handle:
        inputs = json.load(handle)["Regular"]["inputs"]
    original = Path(inputs[0]["path"]).expanduser().resolve()
    stabilized = Path(inputs[1]["path"]).expanduser().resolve()
    for video in (original, stabilized):
        if not video.is_file():
            raise SystemExit(f"Regular comparison source not found: {video}")
    return original, stabilized


def open_capture(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    return capture


def panel(frame, label: str, width: int, height: int):
    scaled = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    canvas = cv2.copyMakeBorder(
        scaled, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(17, 22, 27)
    )
    cv2.putText(
        canvas, label, (12, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
        (255, 255, 255), 1, cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    args = arguments()
    if args.panel_width < 160:
        raise SystemExit("--panel-width must be at least 160")
    original_path, stabilized_path = (
        regular_pair() if args.example == "regular"
        else selected_pair(args.metrics_csv, args.clip)
    )
    original = open_capture(original_path)
    stabilized = open_capture(stabilized_path)
    default_name = (
        "Regular-two-view.mp4" if args.example == "regular"
        else f"{args.clip.replace('/', '-')}-two-view.mp4"
    )
    output = (args.output or ROOT / "results" / "visual_comparisons" / default_name).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.stem}.tmp.mp4")
    try:
        raw_count = int(original.get(cv2.CAP_PROP_FRAME_COUNT))
        stable_count = int(stabilized.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = float(original.get(cv2.CAP_PROP_FPS))
        stable_fps = float(stabilized.get(cv2.CAP_PROP_FPS))
        raw_width = int(original.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_height = int(original.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if raw_count < 1 or stable_count != raw_count:
            raise SystemExit(f"Frame counts differ: original {raw_count}, stabilized {stable_count}")
        if raw_fps <= 0 or abs(raw_fps - stable_fps) > 0.1:
            raise SystemExit(f"Frame rates differ: original {raw_fps}, stabilized {stable_fps}")
        if raw_width < 1 or raw_height < 1:
            raise SystemExit("Original video has invalid dimensions")
        width = args.panel_width + args.panel_width % 2
        height = max(2, round(raw_height * width / raw_width) // 2 * 2)
        writer = cv2.VideoWriter(
            str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), raw_fps,
            (width * 2 + 4, height + 28),
        )
        if not writer.isOpened():
            raise SystemExit(f"Could not write temporary video: {temporary}")
        written = 0
        try:
            for _ in range(raw_count):
                raw_ok, raw_frame = original.read()
                stable_ok, stable_frame = stabilized.read()
                if not raw_ok or not stable_ok:
                    raise SystemExit(f"Video ended early after {written} of {raw_count} frames")
                left = panel(raw_frame, "ORIGINAL", width, height)
                right = panel(stable_frame, "STABILIZED", width, height)
                divider = np.full((height + 28, 4, 3), (17, 22, 27), dtype=np.uint8)
                writer.write(cv2.hconcat((left, divider, right)))
                written += 1
        finally:
            writer.release()
    finally:
        original.release()
        stabilized.release()

    try:
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(temporary), "-c:v", "libx264", "-crf", "18",
                "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(output),
            ],
            check=True,
        )
    except FileNotFoundError as error:
        raise SystemExit("ffmpeg is required for the PowerPoint MP4 export") from error
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {written} synchronized frames: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
