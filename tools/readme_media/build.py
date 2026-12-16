"""Build the README example animations and the examples/ clips.

Source: the NUS run of configs/experiments/benchmark_readme_nus.yaml
(results/readme_nus_20261214/); showcase rule in configs/experiments/benchmark_external.yaml
(amendment 2026-12-16). The README benchmark tables come from results/external_20261215/analyze.py.

    .venv/bin/python tools/readme_media/build.py [RUN_DIR]

Writes:
    docs/assets/showcase_<n>.webp  original | InstantStab strong example, first 6 s, full frame rate,
                                   same central 90% crop on both panels (animated WebP)
    RUN_DIR/showcase.json          which clips were shown and why
    RUN_DIR/showcase_border.csv    per clip: share of frames with black inside the crop window
    examples/<category>.mp4        shipped example clips (category-median Regular, Running), first 10 s
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/readme_nus_20261214"
# The benchmark folder keeps the profile's old name, zero_delay_wide (= instantstab).
ARMS = ["input", "zero_delay_wide"]
SHOWCASE_CATEGORIES = ["Regular", "Running", "Crowd", "Parallax", "Zooming"]
EXAMPLE_CATEGORIES = ["Regular", "Running"]
TILE_WIDTH = 480
CLIP_SECONDS, EXAMPLE_SECONDS = 6, 10
WEBP_QUALITY = 50
# Showcase rule: configs/experiments/benchmark_external.yaml, amendment 2026-12-16.
DISPLAY_CROP = 0.10          # total: 5% trimmed from each edge, both panels
MAX_BORDER_FRAMES = 0.01     # eligible if black shows inside the crop on <= 1% of frames


def rows(arm: str) -> dict[str, dict]:
    with open(RUN / arm / "metrics" / "per_video.csv", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle) if row["status"] == "ok"}


def num(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return math.nan


def select(data: dict[str, dict[str, dict]]) -> dict[str, dict]:
    """Category median clip by instantstab shake removed (lower middle for even counts)."""
    chosen = {}
    for category in EXAMPLE_CATEGORIES:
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


def center_crop(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    dy, dx = round(h * DISPLAY_CROP / 2), round(w * DISPLAY_CROP / 2)
    return frame[dy:h - dy, dx:w - dx]


def border_frames(path: str) -> float:
    """Share of frames with black fill (>0.2% of pixels) inside the crop window."""
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(path)
    bad = total = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        window = cv2.cvtColor(center_crop(frame), cv2.COLOR_BGR2GRAY)
        total += 1
        bad += np.count_nonzero(window < 6) > 0.002 * window.size
    capture.release()
    return bad / total if total else 1.0


def showcase(data: dict[str, dict[str, dict]]) -> dict[str, dict]:
    from concurrent.futures import ProcessPoolExecutor
    clips = sorted(data["zero_delay_wide"])
    paths = [str(RUN / "zero_delay_wide" / "videos" / f"{c}.avi") for c in clips]
    with ProcessPoolExecutor(24) as pool:
        border = dict(zip(clips, pool.map(border_frames, paths)))
    with open(RUN / "showcase_border.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "frames_with_black_in_crop", "instantstab_hf_reduction_percent"])
        for c in clips:
            writer.writerow([c, f"{border[c]:.4f}", f"{num(data['zero_delay_wide'][c], 'independent_hf_reduction_percent'):.2f}"])
    # Every eligible clip (amendment 2026-12-16), highest shake removed first.
    ranked = sorted(((num(r, "independent_hf_reduction_percent"), c) for c, r in data["zero_delay_wide"].items()
                     if r["category"] in SHOWCASE_CATEGORIES and border[c] <= MAX_BORDER_FRAMES
                     and math.isfinite(num(r, "independent_hf_reduction_percent"))), reverse=True)
    chosen = {}
    for rank, (value, clip) in enumerate(ranked, start=1):
        chosen[f"showcase_{rank}"] = {"id": clip, "category": data["zero_delay_wide"][clip]["category"],
                                      "instantstab_hf_reduction_percent": round(value, 2),
                                      "frames_with_black_in_crop": round(border[clip], 4),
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


def animation(clip: str, destination: Path) -> None:
    sources = [("original", data_input_path(clip)),
               ("InstantStab", RUN / "zero_delay_wide" / "videos" / f"{clip}.avi")]
    captures = [cv2.VideoCapture(str(path)) for _, path in sources]
    fps = captures[0].get(cv2.CAP_PROP_FPS) or 30.0
    with tempfile.TemporaryDirectory() as tmp:
        written = 0
        while written < round(CLIP_SECONDS * fps):
            frames = [capture.read() for capture in captures]
            if not all(ok for ok, _ in frames):
                break
            tiles = []
            for (name, _), (_, frame) in zip(sources, frames):
                frame = center_crop(frame)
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
    typical = select(DATA)  # examples/ clips keep the category-median rule
    for category in EXAMPLE_CATEGORIES:
        example(typical[category]["id"], ROOT / "examples" / f"{category.lower()}.mp4")
    chosen = showcase(DATA)
    (RUN / "showcase.json").write_text(json.dumps(chosen, indent=2) + "\n")
    for name, info in chosen.items():
        animation(info["id"], ROOT / "docs" / "assets" / f"{name}.webp")
    print(json.dumps(chosen, indent=2))
