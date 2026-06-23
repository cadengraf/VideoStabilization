import argparse
import time
from pathlib import Path

import cv2


def parse_source(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Record TinyStab training clips")
    parser.add_argument("--source", default="0", help="camera index, device path, or stream URL")
    parser.add_argument("--output-dir", default="train_videos")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", default="mp4v")
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"could not open source {source!r}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise SystemExit("source opened but did not return a frame")

    height, width = frame.shape[:2]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(__file__).resolve().parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / time.strftime("tinystab_%Y%m%d_%H%M%S.mp4")

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*args.fourcc),
        args.fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"could not write {output_path}")

    print(f"recording {args.seconds:.1f}s from {source!r} to {output_path}")
    print("press q or Esc to stop early")
    deadline = time.perf_counter() + args.seconds
    frames = 0

    try:
        while time.perf_counter() < deadline:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            writer.write(frame)
            frames += 1
            if args.preview:
                cv2.imshow("TinyStab dataset recorder", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        cap.release()
        writer.release()
        if args.preview:
            cv2.destroyAllWindows()

    print(f"wrote {frames} frames to {output_path}")


if __name__ == "__main__":
    main()
