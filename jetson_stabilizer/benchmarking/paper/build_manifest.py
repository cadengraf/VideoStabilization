#!/usr/bin/env python3
"""Build a deterministic, video-disjoint evaluation manifest."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="dataset root")
    parser.add_argument("--pattern", default="*-unstab.mp4")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--stable-suffix",
        default="-stab.mp4",
        help="paired reference suffix; set empty to omit references",
    )
    parser.add_argument("--unstable-suffix", default="-unstab.mp4")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    videos = sorted(path for path in root.rglob(args.pattern) if path.is_file())
    if not videos:
        raise SystemExit(f"No videos matching {args.pattern!r} below {root}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "input", "reference", "split", "category"]
    with output.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=fields)
        writer.writeheader()
        for video in videos:
            relative = video.relative_to(root)
            identifier = relative.as_posix()
            if args.unstable_suffix and identifier.endswith(args.unstable_suffix):
                identifier = identifier[: -len(args.unstable_suffix)]
            else:
                identifier = str(relative.with_suffix(""))
            reference = ""
            if args.stable_suffix and video.name.endswith(args.unstable_suffix):
                candidate = video.with_name(
                    video.name[: -len(args.unstable_suffix)] + args.stable_suffix
                )
                if candidate.is_file():
                    reference = str(candidate)
            category = relative.parts[0] if len(relative.parts) > 1 else root.name
            writer.writerow(
                {
                    "id": identifier,
                    "input": str(video),
                    "reference": reference,
                    "split": args.split,
                    "category": category,
                }
            )
    print(f"Wrote {len(videos)} videos to {output}")


if __name__ == "__main__":
    main()
