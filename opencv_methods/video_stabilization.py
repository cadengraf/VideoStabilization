import time
from collections import deque

import cv2
import numpy as np


SOURCE = "/dev/video0"  # file path, camera index, or v4l2 device
BACKEND = "file"  # file, v4l2, gst-usb-mjpeg, gst-usb-yuyv, or gst-csi

CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
CAPTURE_FPS = 30
CAPTURE_FOURCC = "MJPG"

ESTIMATE_WIDTH = 640
ESTIMATE_HEIGHT = 360

SMOOTHING_WINDOW = 18
SMOOTHING_SIGMA = 7.0
CROP_ZOOM = 1.02
OUTPUT_SCALE = 1.0
MAX_SHIFT = 120
MAX_ANGLE = 0.35

SHOW_THREE_PANEL = True
SHOW_PREVIEW = True
WRITE_OUTPUT = False
OUTPUT_FILE = "video_out.mp4"
PRINT_FPS = True
FPS_REPORT_INTERVAL = 1.0


def gst_usb_mjpeg_pipeline(device):
    return (
        f"v4l2src device={device} io-mode=2 ! "
        f"image/jpeg,width={CAPTURE_WIDTH},height={CAPTURE_HEIGHT},framerate={CAPTURE_FPS}/1 ! "
        "nvv4l2decoder mjpeg=1 ! nvvidconv ! "
        "video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def gst_usb_yuyv_pipeline(device):
    return (
        f"v4l2src device={device} io-mode=2 ! "
        f"video/x-raw,format=YUY2,width={CAPTURE_WIDTH},height={CAPTURE_HEIGHT},framerate={CAPTURE_FPS}/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def gst_csi_pipeline(sensor_id):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM),width={CAPTURE_WIDTH},height={CAPTURE_HEIGHT},"
        f"format=NV12,framerate={CAPTURE_FPS}/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def open_camera():
    if BACKEND == "file":
        cap = cv2.VideoCapture(SOURCE)
    elif BACKEND == "v4l2":
        source = int(SOURCE) if str(SOURCE).isdigit() else SOURCE
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAPTURE_FOURCC))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    elif BACKEND == "gst-usb-mjpeg":
        device = SOURCE if str(SOURCE).startswith("/dev/") else f"/dev/video{SOURCE}"
        cap = cv2.VideoCapture(gst_usb_mjpeg_pipeline(device), cv2.CAP_GSTREAMER)
    elif BACKEND == "gst-usb-yuyv":
        device = SOURCE if str(SOURCE).startswith("/dev/") else f"/dev/video{SOURCE}"
        cap = cv2.VideoCapture(gst_usb_yuyv_pipeline(device), cv2.CAP_GSTREAMER)
    elif BACKEND == "gst-csi":
        sensor_id = int(SOURCE) if str(SOURCE).isdigit() else 0
        cap = cv2.VideoCapture(gst_csi_pipeline(sensor_id), cv2.CAP_GSTREAMER)
    else:
        raise ValueError(f"Unknown BACKEND: {BACKEND}")

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {SOURCE!r} with backend {BACKEND!r}")
    return cap


def estimate_gray(frame):
    height, width = frame.shape[:2]
    scale = min(ESTIMATE_WIDTH / width, ESTIMATE_HEIGHT / height, 1.0)
    estimate_size = (max(2, round(width * scale)), max(2, round(height * scale)))
    if estimate_size == (width, height):
        small = frame
    else:
        small = cv2.resize(frame, estimate_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale


def estimate_motion(prev_gray, curr_gray, scale):
    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=300,
        qualityLevel=0.01,
        minDistance=20,
        blockSize=5,
    )
    if prev_pts is None:
        return np.zeros(3, dtype=np.float32)

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if curr_pts is None or status is None:
        return np.zeros(3, dtype=np.float32)

    good = status.ravel() == 1
    if np.count_nonzero(good) < 12:
        return np.zeros(3, dtype=np.float32)

    matrix, _ = cv2.estimateAffinePartial2D(
        prev_pts[good],
        curr_pts[good],
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=500,
        confidence=0.99,
    )
    if matrix is None:
        return np.zeros(3, dtype=np.float32)

    dx = float(matrix[0, 2]) / max(scale, 1e-6)
    dy = float(matrix[1, 2]) / max(scale, 1e-6)
    da = float(np.arctan2(matrix[1, 0], matrix[0, 0]))

    if abs(dx) > MAX_SHIFT or abs(dy) > MAX_SHIFT or abs(da) > MAX_ANGLE:
        return np.zeros(3, dtype=np.float32)
    return np.array([dx, dy, da], dtype=np.float32)


def smooth_trajectory(history):
    samples = np.asarray(history, dtype=np.float32)
    if len(samples) == 1:
        return samples[0]

    distances = np.arange(len(samples) - 1, -1, -1, dtype=np.float32)
    weights = np.exp(-(distances * distances) / (2.0 * SMOOTHING_SIGMA * SMOOTHING_SIGMA))
    weights /= np.sum(weights)
    return np.sum(samples * weights[:, None], axis=0).astype(np.float32)


def warp_matrix(correction, width, height, zoom=1.0):
    dx, dy, da = correction
    cos_a = np.cos(da)
    sin_a = np.sin(da)
    matrix = np.zeros((2, 3), dtype=np.float32)
    matrix[0, 0] = zoom * cos_a
    matrix[0, 1] = -zoom * sin_a
    matrix[1, 0] = zoom * sin_a
    matrix[1, 1] = zoom * cos_a
    matrix[0, 2] = dx + (1.0 - zoom) * width / 2
    matrix[1, 2] = dy + (1.0 - zoom) * height / 2
    return matrix


def scale_output(frame):
    if OUTPUT_SCALE == 1.0:
        return frame

    height, width = frame.shape[:2]
    output_size = (round(width * OUTPUT_SCALE), round(height * OUTPUT_SCALE))
    return cv2.resize(frame, output_size, interpolation=cv2.INTER_LANCZOS4)


def add_label(frame, text, fps=None):
    labeled = frame.copy()
    label = text if fps is None else f"{text} | FPS {fps:.1f}"
    cv2.putText(
        labeled,
        label,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    return labeled


def main():
    cap = open_camera()
    ok, prev = cap.read()
    if not ok or prev is None:
        cap.release()
        raise RuntimeError("Camera opened, but no frame was read")

    height, width = prev.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or CAPTURE_FPS
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_text = "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))
    output_width = round(width * OUTPUT_SCALE)
    output_height = round(height * OUTPUT_SCALE)
    writer = None
    if WRITE_OUTPUT:
        writer = cv2.VideoWriter(
            OUTPUT_FILE,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (output_width, output_height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open {OUTPUT_FILE!r} for writing")

    print(
        f"Opened {SOURCE!r} with {BACKEND}: "
        f"{width}x{height} at {fps:.1f} FPS, fourcc {fourcc_text!r}"
    )
    print(f"Estimating motion at up to {ESTIMATE_WIDTH}x{ESTIMATE_HEIGHT}")
    print(f"Smoothing trajectory with a {SMOOTHING_WINDOW}-frame rolling Gaussian window")
    print(f"Fixed clean crop: {CROP_ZOOM:.2f}x")
    print(f"Output resolution: {output_width}x{output_height}")
    if WRITE_OUTPUT:
        print(f"Writing stabilized video to {OUTPUT_FILE!r}")
    print("Press q or Esc to quit.")

    prev_gray, prev_scale = estimate_gray(prev)
    trajectory = np.zeros(3, dtype=np.float32)
    trajectory_history = deque([trajectory.copy()], maxlen=SMOOTHING_WINDOW)
    display_fps = None
    last_time = time.perf_counter()
    start_time = last_time
    report_time = last_time
    frame_count = 0
    report_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        curr_gray, curr_scale = estimate_gray(frame)
        motion = estimate_motion(prev_gray, curr_gray, min(prev_scale, curr_scale))

        trajectory += motion
        trajectory_history.append(trajectory.copy())
        smoothed_trajectory = smooth_trajectory(trajectory_history)
        correction = smoothed_trajectory - trajectory

        stabilized = cv2.warpAffine(
            frame,
            warp_matrix(correction, width, height),
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        cropped_stabilized = cv2.warpAffine(
            frame,
            warp_matrix(correction, width, height, CROP_ZOOM),
            (width, height),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        output_frame = scale_output(cropped_stabilized)

        if writer is not None:
            writer.write(output_frame)

        now = time.perf_counter()
        instant_fps = 1.0 / max(now - last_time, 1e-6)
        display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
        last_time = now
        frame_count += 1
        report_frames += 1

        if PRINT_FPS and now - report_time >= FPS_REPORT_INTERVAL:
            report_fps = report_frames / max(now - report_time, 1e-6)
            avg_fps = frame_count / max(now - start_time, 1e-6)
            print(f"FPS current {report_fps:.1f} | smoothed {display_fps:.1f} | average {avg_fps:.1f}")
            report_time = now
            report_frames = 0

        if SHOW_PREVIEW:
            if SHOW_THREE_PANEL:
                preview = cv2.hconcat(
                    [
                        add_label(frame, "raw", display_fps),
                        add_label(stabilized, "stabilized border check"),
                        add_label(cropped_stabilized, f"fixed crop {CROP_ZOOM:.2f}x"),
                    ]
                )
                if preview.shape[1] > 1920:
                    preview = cv2.resize(preview, (preview.shape[1] // 2, preview.shape[0] // 2))
            else:
                preview = add_label(cropped_stabilized, "cropped clean", display_fps)
            cv2.imshow("raw | stabilized border check | cropped clean", preview)

            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

        prev_gray = curr_gray
        prev_scale = curr_scale

    cap.release()
    if writer is not None:
        writer.release()
    if SHOW_PREVIEW:
        cv2.destroyAllWindows()
    if PRINT_FPS and frame_count:
        elapsed = time.perf_counter() - start_time
        print(f"Final average FPS: {frame_count / max(elapsed, 1e-6):.1f} over {frame_count} frames")


if __name__ == "__main__":
    main()
