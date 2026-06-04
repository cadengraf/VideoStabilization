import argparse
import logging
import sys
import time
from pathlib import Path

import cv2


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
    parser = argparse.ArgumentParser(description="Live USB camera Stabilo experiment")
    parser.add_argument("--source", default="/dev/video0")
    parser.add_argument("--backend", default="raw-opencv", choices=["raw-opencv", "v4l2"])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--detector", default="orb", choices=["orb", "sift", "rsift", "brisk", "kaze", "akaze"])
    parser.add_argument("--matcher", default="bf", choices=["bf", "flann"])
    parser.add_argument("--filter", default="ratio", choices=["none", "ratio", "distance"])
    parser.add_argument("--transform", default="affine", choices=["affine", "projective"])
    parser.add_argument("--downsample-ratio", type=float, default=0.5)
    parser.add_argument("--max-features", type=int, default=1000)
    parser.add_argument("--preview-scale", type=float, default=0.75)
    parser.add_argument("--write-output", action="store_true")
    parser.add_argument("--output", default=str(ROOT_DIR / "videos" / "stabilo_live_usb.mp4"))
    parser.add_argument("--verbose-stabilo", action="store_true")
    return parser.parse_args()


def open_capture(args):
    if args.backend == "raw-opencv":
        cap = cv2.VideoCapture(args.source)
    elif args.backend == "v4l2":
        source = int(args.source) if str(args.source).isdigit() else args.source
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        raise ValueError(f"Unknown backend: {args.backend}")

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {args.source!r} with backend {args.backend!r}")
    return cap


def capture_fourcc_text(cap):
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    if fourcc <= 0:
        return "unknown"
    return "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))


def add_label(frame, text, fps=None):
    labeled = frame.copy()
    label = text if fps is None else f"{text} | FPS {fps:.1f}"
    cv2.putText(labeled, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    return labeled


def resize_preview(frame, scale):
    if scale == 1.0:
        return frame
    size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def create_writer(path, fps, size):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not write {path!r}")
    return writer


def main():
    args = parse_args()
    Stabilizer = import_stabilo()
    if not args.verbose_stabilo:
        logging.getLogger("stabilo").setLevel(logging.ERROR)
        logging.getLogger("stabilo.stabilo").setLevel(logging.ERROR)

    cap = open_capture(args)
    ok, reference = cap.read()
    if not ok or reference is None:
        cap.release()
        raise RuntimeError("Camera opened, but no frame was read")

    height, width = reference.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    writer = create_writer(args.output, fps, (width, height)) if args.write_output else None

    stabilizer = Stabilizer(
        detector_name=args.detector,
        matcher_name=args.matcher,
        filter_type=args.filter,
        transformation_type=args.transform,
        downsample_ratio=args.downsample_ratio,
        max_features=args.max_features,
        ransac_method=cv2.RANSAC,
        mask_use=False,
        benchmark=False,
    )
    stabilizer.set_ref_frame(reference)

    print(
        f"Opened {args.source!r} with {args.backend}: "
        f"{width}x{height} at {fps:.1f} FPS, fourcc {capture_fourcc_text(cap)!r}"
    )
    print("First frame is the Stabilo reference frame.")
    print("Press r to reset reference, q or Esc to quit.")

    display_fps = None
    last_time = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        try:
            stabilizer.stabilize(frame)
            stabilized = stabilizer.warp_cur_frame()
        except cv2.error:
            stabilized = frame
        if stabilized is None:
            stabilized = frame

        if writer is not None:
            writer.write(stabilized)

        now = time.perf_counter()
        instant_fps = 1.0 / max(now - last_time, 1e-6)
        display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
        last_time = now

        preview = cv2.hconcat(
            [
                add_label(frame, "raw", display_fps),
                add_label(stabilized, "stabilo"),
            ]
        )
        preview = resize_preview(preview, args.preview_scale)
        cv2.imshow("raw | stabilo live", preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            stabilizer.set_ref_frame(frame)
            print("Reset Stabilo reference frame.")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
