"""Build the README benchmark table, example GIFs and examples/ clips.

Source: the NUS benchmark run declared in
configs/experiments/benchmark_readme_nus.yaml (results/readme_nus_20261214/).

    .venv/bin/python tools/readme_media/build.py [RUN_DIR]

Writes:
    docs/assets/<category>.webp  original | InstantStab, first 6 s, full frame rate (animated WebP)
    examples/<category>.mp4      shipped example clips (Regular, Running), first 10 s
    RUN_DIR/table.md             the tables pasted into README.md
    RUN_DIR/selection.json       which clip was chosen per category and why
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/readme_nus_20261214"
ARMS = ["input", "jetson", "zero_delay_wide", "pi_zero", "lookahead_100ms", "quality", "libvidstab"]
CATEGORIES = ["Regular", "Crowd", "Parallax", "QuickRotation", "Running", "Zooming"]
GIF_CATEGORIES = ["Regular", "Running", "QuickRotation", "Zooming"]
EXAMPLE_CATEGORIES = ["Regular", "Running"]
DELAY = {"input": "-", "jetson": "0", "zero_delay_wide": "0", "pi_zero": "0",
         "lookahead_100ms": "3 frames (100 ms)", "quality": "0", "libvidstab": "whole video (offline)"}
# Benchmark folders keep the profile name used when the run was declared.
DISPLAY = {"zero_delay_wide": "instantstab"}
TILE_WIDTH = 480
GIF_SECONDS, EXAMPLE_SECONDS = 6, 10
WEBP_QUALITY = 50


def rows(arm: str) -> dict[str, dict]:
    with open(RUN / arm / "metrics" / "per_video.csv", newline="") as handle:
        data = {row["id"]: row for row in csv.DictReader(handle) if row["status"] == "ok"}
    # Coverage recomputed with the fixed geometry (see RUN/coverage.py); required.
    with open(RUN / arm / "metrics" / "coverage_fixed.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            data[row["id"]].update(row)
    return data


def num(row: dict, key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, ValueError):
        return math.nan
    return value


def finite(values) -> list[float]:
    return [v for v in values if math.isfinite(v)]


def timing() -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for size in ("640x360", "1280x720"):
        path = RUN / f"timing_{size}.jsonl"
        if not path.is_file():
            continue
        per: dict[str, list[float]] = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "profile" in row:
                per.setdefault(row["profile"], []).append(row["median_ms"])
        for profile, values in per.items():
            result.setdefault({v: k for k, v in DISPLAY.items()}.get(profile, profile), {})[size] = median(values)
    return result


def tables(data: dict[str, dict[str, dict]]) -> str:
    speed = timing()
    lines = [
        "| Method | Delay | Shake removed (median) | Shake removed (mean) | Image kept | Black border | Distortion (p05) | ms/frame 360p | ms/frame 720p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        clips = data[arm].values()
        hf = finite(num(r, "independent_hf_reduction_percent") for r in clips)
        kept = finite(num(r, "retained_source_area_mean") for r in clips)
        border = finite(1.0 - num(r, "valid_output_coverage_mean") for r in clips)
        dist = finite(num(r, "distortion_score_p05") for r in clips)
        t = speed.get(arm, {})
        ms = lambda size: f"{t[size]:.1f}" if size in t else "-"  # noqa: E731
        name = f"`{DISPLAY.get(arm, arm)}`" if arm not in ("input", "libvidstab") else arm
        lines.append(
            f"| {name} | {DELAY[arm]} | {median(hf):.1f}% | {mean(hf):.1f}% | {100 * mean(kept):.0f}% "
            f"| {100 * mean(border):.1f}% | {mean(dist):.3f} | {ms('640x360')} | {ms('1280x720')} |"
        )
    lines += ["", "| Method | " + " | ".join(CATEGORIES) + " |", "|---|" + "---|" * len(CATEGORIES)]
    for arm in ARMS[1:]:
        cells = []
        for category in CATEGORIES:
            hf = finite(num(r, "independent_hf_reduction_percent")
                        for r in data[arm].values() if r["category"] == category)
            cells.append(f"{median(hf):.1f}%")
        name = f"`{DISPLAY.get(arm, arm)}`" if arm != "libvidstab" else arm
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    counts = {c: sum(r["category"] == c for r in data["input"].values()) for c in CATEGORIES}
    lines += ["", "Clips per category: " + ", ".join(f"{c} {n}" for c, n in counts.items())]
    return "\n".join(lines) + "\n"


def select(data: dict[str, dict[str, dict]]) -> dict[str, dict]:
    """Category median clip by instantstab shake removed (lower middle for even counts)."""
    chosen = {}
    for category in GIF_CATEGORIES:
        ranked = sorted(
            (num(r, "independent_hf_reduction_percent"), clip)
            for clip, r in data["zero_delay_wide"].items()
            if r["category"] == category and math.isfinite(num(r, "independent_hf_reduction_percent"))
        )
        value, clip = ranked[(len(ranked) - 1) // 2]
        chosen[category] = {"id": clip, "instantstab_hf_reduction_percent": round(value, 2),
                            "rank": f"{(len(ranked) - 1) // 2 + 1} of {len(ranked)}",
                            "input": data["input"][clip]["input"]}
    return chosen


def label(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    # Fixed guide lines at 1/3 and 2/3 of the tile: shake shows as motion against them.
    h_img, w_img = out.shape[:2]
    guides = out.copy()
    for y in (h_img // 3, 2 * h_img // 3):
        cv2.line(guides, (0, y), (w_img, y), (255, 255, 255), 1, cv2.LINE_AA)
    for x in (w_img // 3, 2 * w_img // 3):
        cv2.line(guides, (x, 0), (x, h_img), (255, 255, 255), 1, cv2.LINE_AA)
    out = cv2.addWeighted(guides, 0.45, out, 0.55, 0)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(out, (0, 0), (w + 12, h + 14), (0, 0, 0), -1)
    cv2.putText(out, text, (6, h + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def gif(category: str, clip: str, destination: Path) -> None:
    sources = [("original", data_input_path(clip)),
               ("InstantStab", RUN / "zero_delay_wide" / "videos" / f"{clip}.avi")]
    captures = [cv2.VideoCapture(str(path)) for _, path in sources]
    fps = captures[0].get(cv2.CAP_PROP_FPS) or 30.0
    with tempfile.TemporaryDirectory() as tmp:
        written = 0
        while written < round(GIF_SECONDS * fps):
            frames = [capture.read() for capture in captures]
            if not all(ok for ok, _ in frames):
                break
            tiles = []
            for (name, _), (_, frame) in zip(sources, frames):
                h = round(frame.shape[0] * TILE_WIDTH / frame.shape[1]) // 2 * 2
                tiles.append(label(cv2.resize(frame, (TILE_WIDTH, h), interpolation=cv2.INTER_AREA), name))
            gap = np.full((tiles[0].shape[0], 4, 3), 255, np.uint8)
            cv2.imwrite(f"{tmp}/{written:04d}.png", np.hstack([tiles[0], gap, tiles[1]]))
            written += 1
        for capture in captures:
            capture.release()
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", f"{fps:.3f}",
             "-i", f"{tmp}/%04d.png", "-c:v", "libwebp_anim", "-quality", str(WEBP_QUALITY),
             "-compression_level", "6", "-loop", "0", str(destination)],
            check=True,
        )


def data_input_path(clip: str) -> Path:
    return Path(DATA["input"][clip]["input"])


def example(clip: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(data_input_path(clip)),
         "-t", str(EXAMPLE_SECONDS), "-an", "-c:v", "libx264", "-crf", "20", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)],
        check=True,
    )


if __name__ == "__main__":
    DATA = {arm: rows(arm) for arm in ARMS}
    missing = {arm: len(DATA["input"]) - len(DATA[arm]) for arm in ARMS if len(DATA[arm]) != len(DATA["input"])}
    if missing:
        print(f"WARNING clips missing per arm: {missing}")
    (RUN / "table.md").write_text(tables(DATA))
    chosen = select(DATA)
    (RUN / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
    for category, info in chosen.items():
        gif(category, info["id"], ROOT / "docs" / "assets" / f"{category.lower()}.webp")
        if category in EXAMPLE_CATEGORIES:
            example(info["id"], ROOT / "examples" / f"{category.lower()}.mp4")
    print((RUN / "table.md").read_text())
    print(json.dumps(chosen, indent=2))
