"""One-command video stabilization: ``jetsonstab VIDEO [--profile NAME|all]``.

For each profile it writes the stabilized video and a labelled side-by-side
comparison (input | output). With ``--profile all`` it also writes one grid
video with the input and every profile.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .api import Stabilizer
from .config import PROFILE_DIRECTORY

#: Profiles in display order (the shipped default first).
PROFILES = ("jetson", "zero_delay_wide", "pi_zero", "lookahead_100ms", "quality")


def available_profiles() -> list[str]:
    names = {path.stem for path in PROFILE_DIRECTORY.glob("*.yaml")}
    return [name for name in PROFILES if name in names] + sorted(names - set(PROFILES))


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    scale = max(0.5, frame.shape[1] / 900)
    thickness = max(1, round(scale * 2))
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(out, (0, 0), (w + 16, h + 18), (0, 0, 0), -1)
    cv2.putText(out, text, (8, h + 9), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def _grid(tiles: Sequence[np.ndarray], columns: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    blank = np.zeros_like(tiles[0])
    rows = []
    for start in range(0, len(tiles), columns):
        row = list(tiles[start:start + columns])
        row += [blank] * (columns - len(row))
        rows.append(np.hstack(row))
    grid = np.vstack(rows)
    if grid.shape[1] > 1920:  # keep comparison files a sensible size
        factor = 1920 / grid.shape[1]
        grid = cv2.resize(grid, (1920, round(grid.shape[0] * factor) // 2 * 2),
                          interpolation=cv2.INTER_AREA)
    return grid


def _writer(path: Path, fps: float, frame: np.ndarray) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Could not open a video writer for {path}")


def stabilize_file(
    source: str | Path,
    profiles: Sequence[str] = ("jetson",),
    outdir: str | Path = "outputs",
    compare: bool = True,
    show: bool = False,
    max_frames: int = 0,
) -> dict[str, dict]:
    """Stabilize ``source`` with each profile; return per-profile summaries."""
    source = Path(source).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No such video: {source}")
    outdir = Path(outdir)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames:
        total = min(total, max_frames) if total else max_frames

    stabilizers = {name: Stabilizer(profile=name) for name in profiles}
    held: dict[str, list[np.ndarray]] = {name: [] for name in profiles}  # lookahead alignment
    inputs: list[np.ndarray] = []
    writers: dict[str, cv2.VideoWriter] = {}
    compare_writers: dict[str, cv2.VideoWriter] = {}
    grid_writer = None
    compute_ms = {name: 0.0 for name in profiles}
    written = 0
    stem = source.stem
    paths: dict[str, dict] = {
        name: {"video": outdir / f"{stem}_{name}.mp4",
               "compare": outdir / f"{stem}_{name}_compare.mp4" if compare else None}
        for name in profiles
    }
    grid_path = outdir / f"{stem}_all_profiles.mp4" if compare and len(profiles) > 1 else None

    def emit(force: bool = False) -> None:
        nonlocal written, grid_writer
        while inputs and all(held[name] for name in profiles):
            original = inputs.pop(0)
            outputs = {name: held[name].pop(0) for name in profiles}
            for name, frame in outputs.items():
                if name not in writers:
                    writers[name] = _writer(paths[name]["video"], fps, frame)
                writers[name].write(frame)
                if compare:
                    pair = _grid([_label(original, "input"), _label(frame, name)], 2)
                    if name not in compare_writers:
                        compare_writers[name] = _writer(paths[name]["compare"], fps, pair)
                    compare_writers[name].write(pair)
            if grid_path is not None:
                tiles = [_label(original, "input")] + [_label(outputs[n], n) for n in profiles]
                grid = _grid(tiles, 3)
                if grid_writer is None:
                    grid_writer = _writer(grid_path, fps, grid)
                grid_writer.write(grid)
            if show:
                view = _grid([_label(original, "input")] + [_label(outputs[n], n) for n in profiles], 3)
                cv2.imshow("jetsonstab (q to stop)", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    raise KeyboardInterrupt
            written += 1
            if total and (written % 30 == 0 or written == total):
                print(f"\r  frame {written}/{total}", end="", flush=True)

    index = 0
    try:
        while not max_frames or index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            inputs.append(frame)
            for name, stabilizer in stabilizers.items():
                tick = time.perf_counter()
                result = stabilizer.process_result(frame, timestamp=index / fps)
                compute_ms[name] += (time.perf_counter() - tick) * 1000.0
                if result is not None:
                    held[name].append(result.frame)
            index += 1
            emit()
        for name, stabilizer in stabilizers.items():
            tick = time.perf_counter()
            flushed = stabilizer.flush()
            compute_ms[name] += (time.perf_counter() - tick) * 1000.0
            held[name].extend(result.frame for result in flushed)
        emit()
    except KeyboardInterrupt:
        print("\n  stopped early")
    finally:
        capture.release()
        for writer in [*writers.values(), *compare_writers.values(), grid_writer]:
            if writer is not None:
                writer.release()
        if show:
            cv2.destroyAllWindows()
    print()
    summary = {}
    for name in profiles:
        summary[name] = {
            "frames": written,
            "ms_per_frame": compute_ms[name] / max(index, 1),
            **paths[name],
        }
    if grid_path is not None:
        summary["_grid"] = {"video": grid_path}
    return summary


def run_cli(source: str, profile: str, outdir: str, compare: bool, show: bool,
            max_frames: int) -> int:
    names = available_profiles() if profile == "all" else [p.strip() for p in profile.split(",")]
    unknown = [n for n in names if n not in available_profiles()]
    if unknown:
        print(f"Unknown profile {unknown}. Choose from: {', '.join(available_profiles())}, or all")
        return 2
    print(f"Stabilizing {source} with {', '.join(names)}")
    start = time.perf_counter()
    summary = stabilize_file(source, names, outdir, compare, show, max_frames)
    elapsed = time.perf_counter() - start
    print(f"\n{'profile':<18}{'ms/frame':>9}   output")
    for name in names:
        row = summary[name]
        print(f"{name:<18}{row['ms_per_frame']:>9.1f}   {row['video']}")
        if row["compare"]:
            print(f"{'':<27}   {row['compare']}  (side by side)")
    if "_grid" in summary:
        print(f"\nAll profiles together: {summary['_grid']['video']}")
    frames = summary[names[0]]["frames"]
    print(f"\n{frames} frames in {elapsed:.1f} s (ms/frame = time inside the stabilizer; decode/encode excluded)")
    return 0
