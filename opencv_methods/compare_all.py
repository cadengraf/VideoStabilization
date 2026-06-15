import cv2
import numpy as np


ORIGINAL_VIDEO = "peepo_video3.mp4"
REALTIME_VIDEO = "jetson_stabilized.mp4"
OFFLINE_VIDEO = "offline_stabilized.mp4"
OUTPUT_VIDEO = "compare_all.mp4"

SHOW_PREVIEW = False
WRITE_OUTPUT = True
MAX_PREVIEW_WIDTH = 1800
MISSING_FRAME_MODE = "hold"  # hold or black


def add_label(frame, text):
    labeled = frame.copy()
    cv2.putText(
        labeled,
        text,
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    return labeled


def resize_to(frame, width, height):
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def read_or_fill(cap, last_frame, width, height):
    ok, frame = cap.read()
    if ok and frame is not None:
        return resize_to(frame, width, height), True
    if MISSING_FRAME_MODE == "hold" and last_frame is not None:
        return last_frame, False
    return None, False


def main():
    original = cv2.VideoCapture(ORIGINAL_VIDEO)
    realtime = cv2.VideoCapture(REALTIME_VIDEO)
    offline = cv2.VideoCapture(OFFLINE_VIDEO)

    for name, cap in (
        (ORIGINAL_VIDEO, original),
        (REALTIME_VIDEO, realtime),
        (OFFLINE_VIDEO, offline),
    ):
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {name!r}")

    fps = original.get(cv2.CAP_PROP_FPS) or 30
    width = int(original.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(original.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if WRITE_OUTPUT:
        writer = cv2.VideoWriter(
            OUTPUT_VIDEO,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width * 3, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not write {OUTPUT_VIDEO!r}")

    print(f"Comparing {ORIGINAL_VIDEO!r}, {REALTIME_VIDEO!r}, and {OFFLINE_VIDEO!r}")
    print(f"Writing three-way comparison to {OUTPUT_VIDEO!r}")

    total_frames = max(
        int(original.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(realtime.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(offline.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    black_frame = np.zeros((height, width, 3), dtype=np.uint8)
    last_original = None
    last_realtime = None
    last_offline = None

    for _ in range(total_frames):
        original_frame, original_ok = read_or_fill(original, last_original, width, height)
        realtime_frame, realtime_ok = read_or_fill(realtime, last_realtime, width, height)
        offline_frame, offline_ok = read_or_fill(offline, last_offline, width, height)

        original_frame = original_frame if original_frame is not None else black_frame
        realtime_frame = realtime_frame if realtime_frame is not None else black_frame
        offline_frame = offline_frame if offline_frame is not None else black_frame

        if original_ok:
            last_original = original_frame
        if realtime_ok:
            last_realtime = realtime_frame
        if offline_ok:
            last_offline = offline_frame

        combined = cv2.hconcat(
            [
                add_label(original_frame, "original"),
                add_label(realtime_frame, "realtime-style"),
                add_label(offline_frame, "offline"),
            ]
        )

        if writer is not None:
            writer.write(combined)

        if SHOW_PREVIEW:
            preview = combined
            if preview.shape[1] > MAX_PREVIEW_WIDTH:
                scale = MAX_PREVIEW_WIDTH / preview.shape[1]
                preview = cv2.resize(
                    preview,
                    (MAX_PREVIEW_WIDTH, int(preview.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imshow("original | realtime-style | offline", preview)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    original.release()
    realtime.release()
    offline.release()
    if writer is not None:
        writer.release()
    if SHOW_PREVIEW:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
