"""Run the external two-pass libvidstab baseline on a common manifest."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path


FIELDS = ("id", "input", "output", "reference", "split", "category", "method", "status", "error")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def resolve(value: str, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def require_vidstab() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("FFmpeg is required for the external libvidstab baseline.")
    filters = subprocess.run(
        [ffmpeg, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if "vidstabdetect" not in filters or "vidstabtransform" not in filters:
        raise SystemExit("This FFmpeg build does not include libvidstab filters.")
    return ffmpeg


def run_video(ffmpeg: str, source: Path, output: Path, transform: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    transform.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vf", f"vidstabdetect=shakiness=5:accuracy=15:result={transform}",
            "-an", "-f", "null", "-",
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vf",
            f"vidstabtransform=input={transform}:smoothing=30:optzoom=0:crop=black:interpol=bicubic",
            "-an", "-c:v", "mpeg4", "-q:v", "3", str(output),
        ],
        check=True,
    )


def main() -> int:
    args = parse_args()
    ffmpeg = require_vidstab()
    manifest = Path(args.manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    with manifest.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    if args.limit:
        entries = entries[: args.limit]
    rows = []
    for index, entry in enumerate(entries, start=1):
        source = resolve(entry["input"], manifest.parent)
        relative = Path(*Path(entry["id"]).parts).with_suffix(".mp4")
        output = output_dir / "videos" / relative
        transform = output_dir / "transforms" / relative.with_suffix(".trf")
        row = {
            **entry,
            "input": str(source),
            "output": str(output),
            "method": "libvidstab",
            "status": "ok",
            "error": "",
        }
        print(f"[{index}/{len(entries)}] {entry['id']}", flush=True)
        try:
            if args.overwrite or not output.is_file():
                run_video(ffmpeg, source, output, transform)
        except Exception as error:
            row.update(status="failed", error=str(error))
        rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_manifest = output_dir / "manifest.csv"
    with output_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in FIELDS} for row in rows)
    metadata = {
        "implementation": "FFmpeg libvidstab vidstabdetect + vidstabtransform",
        "causal": False,
        "passes": 2,
        "zoom": 1.0,
        "manifest": str(manifest),
        "command_parameters": {
            "detect": "shakiness=5:accuracy=15",
            "transform": "smoothing=30:optzoom=0:crop=black:interpol=bicubic",
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit("One or more libvidstab videos failed; see manifest.csv")
    print(f"External baseline manifest: {output_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
