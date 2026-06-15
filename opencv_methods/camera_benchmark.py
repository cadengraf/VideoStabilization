import time

import cv2


DEVICE = "/dev/video0"
SECONDS_PER_MODE = 5.0

MODES = [
    ("raw-opencv-default", "raw-opencv", None, None, None),
    ("v4l2-mjpg-1280x720", "v4l2", 1280, 720, "MJPG"),
    ("v4l2-mjpg-848x480", "v4l2", 848, 480, "MJPG"),
    ("v4l2-mjpg-640x480", "v4l2", 640, 480, "MJPG"),
    ("v4l2-yuyv-640x480", "v4l2", 640, 480, "YUYV"),
    ("v4l2-yuyv-848x480", "v4l2", 848, 480, "YUYV"),
]


def fourcc_text(cap):
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    if fourcc <= 0:
        return "unknown"
    return "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))


def open_capture(backend, width, height, fourcc):
    if backend == "raw-opencv":
        return cv2.VideoCapture(DEVICE)

    cap = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
    if fourcc is not None:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def benchmark_mode(name, backend, width, height, fourcc):
    cap = open_capture(backend, width, height, fourcc)
    if not cap.isOpened():
        print(f"{name}: failed to open")
        return

    for _ in range(10):
        cap.read()

    read_times = []
    frames = 0
    deadline = time.perf_counter() + SECONDS_PER_MODE
    while time.perf_counter() < deadline:
        start = time.perf_counter()
        ok, frame = cap.read()
        elapsed = time.perf_counter() - start
        if not ok or frame is None:
            continue
        read_times.append(elapsed)
        frames += 1

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fourcc = fourcc_text(cap)
    actual_fps = frames / SECONDS_PER_MODE
    mean_read_ms = 1000.0 * sum(read_times) / max(len(read_times), 1)
    cap.release()

    print(
        f"{name}: {actual_fps:.1f} FPS | read {mean_read_ms:.1f} ms | "
        f"{actual_width}x{actual_height} | fourcc {actual_fourcc!r}"
    )


def main():
    print(f"Benchmarking {DEVICE} for {SECONDS_PER_MODE:.1f}s per mode")
    for mode in MODES:
        benchmark_mode(*mode)


if __name__ == "__main__":
    main()
