import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]


def import_stabilo():
    repo_root = str(ROOT_DIR)
    script_dir = str(Path(__file__).resolve().parent)
    removed = []
    for path in list(sys.path):
        if path in ("", repo_root, script_dir):
            sys.path.remove(path)
            removed.append(path)
    try:
        from stabilo import Stabilizer
    finally:
        for path in reversed(removed):
            sys.path.insert(0, path)
    return Stabilizer


def parse_args():
    parser = argparse.ArgumentParser(description="Whole-video Stabilo experiment")
    parser.add_argument("--input", default=str(ROOT_DIR / "videos" / "peepo_video3.mp4"))
    parser.add_argument("--output", default=str(ROOT_DIR / "videos" / "stabilo_output.mp4"))
    parser.add_argument("--compare-output", default=str(ROOT_DIR / "videos" / "stabilo_side_by_side.mp4"))
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--reference-frame", type=int, default=0)
    parser.add_argument("--detector", default="orb", choices=["orb", "sift", "rsift", "brisk", "kaze", "akaze"])
    parser.add_argument("--matcher", default="bf", choices=["bf", "flann"])
    parser.add_argument("--filter", default="ratio", choices=["none", "ratio", "distance"])
    parser.add_argument("--transform", default="affine", choices=["affine", "projective"])
    parser.add_argument("--downsample-ratio", type=float, default=0.5)
    parser.add_argument("--max-features", type=int, default=1500)
    parser.add_argument("--ransac-method", type=int, default=cv2.RANSAC)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--verbose-stabilo", action="store_true")
    return parser.parse_args()


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {path}")
    return cap


def frame_at(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read reference frame {index}")
    return frame


def add_label(frame, text):
    labeled = frame.copy()
    cv2.putText(
        labeled,
        text,
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2,
    )
    return labeled


def create_writer(path, fps, size):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not write video: {path}")
    return writer


def main():
    args = parse_args()
    Stabilizer = import_stabilo()
    if not args.verbose_stabilo:
        logging.getLogger("stabilo").setLevel(logging.ERROR)
        logging.getLogger("stabilo.stabilo").setLevel(logging.ERROR)

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    compare_path = Path(args.compare_output).expanduser().resolve()

    cap = open_video(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    reference = frame_at(cap, args.reference_frame)
    stabilizer = Stabilizer(
        detector_name=args.detector,
        matcher_name=args.matcher,
        filter_type=args.filter,
        transformation_type=args.transform,
        downsample_ratio=args.downsample_ratio,
        max_features=args.max_features,
        ransac_method=args.ransac_method,
        clahe=args.clahe,
        mask_use=False,
        benchmark=False,
    )
    stabilizer.set_ref_frame(reference)

    output_writer = create_writer(output_path, fps, (width, height))
    compare_writer = None
    if not args.no_compare:
        compare_writer = create_writer(compare_path, fps, (width * 2, height))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_index = 0
    start = time.perf_counter()

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    if compare_writer is not None:
        print(f"Comparison: {compare_path}")
    print(f"Frames: {total_frames}, size: {width}x{height}, fps: {fps:.2f}")
    print(
        "Stabilo: "
        f"{args.detector} + {args.matcher}/{args.filter} + {args.transform}, "
        f"downsample {args.downsample_ratio}, max_features {args.max_features}"
    )

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if frame_index == args.reference_frame:
            stabilized = frame
        else:
            try:
                stabilizer.stabilize(frame)
                stabilized = stabilizer.warp_cur_frame()
            except cv2.error as error:
                print(f"Frame {frame_index}: Stabilo failed, using original frame. {error}")
                stabilized = frame
            if stabilized is None:
                stabilized = frame

        output_writer.write(stabilized)
        if compare_writer is not None:
            compare_writer.write(
                cv2.hconcat(
                    [
                        add_label(frame, "original"),
                        add_label(stabilized, "stabilo"),
                    ]
                )
            )

        frame_index += 1
        if frame_index % 120 == 0:
            elapsed = time.perf_counter() - start
            speed = frame_index / max(elapsed, 1e-6)
            print(f"Processed {frame_index}/{total_frames} frames at {speed:.1f} FPS")

    cap.release()
    output_writer.release()
    if compare_writer is not None:
        compare_writer.release()

    elapsed = time.perf_counter() - start
    print(f"Done. Processed {frame_index} frames in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
