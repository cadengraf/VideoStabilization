import argparse
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import cv2


DEFAULT_SOURCE = "/dev/video0"
DEFAULT_BACKEND = "raw-opencv"  # raw-opencv, v4l2, gst-usb-mjpeg, gst-usb-yuyv, gst-csi, or file
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
DEFAULT_FOURCC = "MJPG"

DEFAULT_ESTIMATE_WIDTH = 320
DEFAULT_ESTIMATE_HEIGHT = 180
DEFAULT_ZOOM = 1.04
DEFAULT_SMOOTHING_SECONDS = 0.6
DEFAULT_PREVIEW_SCALE = 0.5

MIN_FEATURES = 60
MAX_CORNERS = 220
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 16
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 2
MIN_TRACKS = 12

MOTION_DEADBAND_SHIFT = 0.25
MOTION_DEADBAND_ANGLE = 0.001
MAX_SHIFT = 120
MAX_ANGLE = 0.35
MAX_CORRECTION_SHIFT = 80
MAX_CORRECTION_ANGLE = 0.25


def parse_args():
    parser = argparse.ArgumentParser(description="Realtime OpenCV affine stabilizer")
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--backend", default=DEFAULT_BACKEND)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--fourcc", default=DEFAULT_FOURCC)
    parser.add_argument("--estimate-width", type=int, default=DEFAULT_ESTIMATE_WIDTH)
    parser.add_argument("--estimate-height", type=int, default=DEFAULT_ESTIMATE_HEIGHT)
    parser.add_argument("--zoom", type=float, default=DEFAULT_ZOOM)
    parser.add_argument("--smoothing-seconds", type=float, default=DEFAULT_SMOOTHING_SECONDS)
    parser.add_argument("--output", default="jetson_stabilized.mp4")
    parser.add_argument("--write-output", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--three-panel", action="store_true")
    parser.add_argument("--fps-report", action="store_true")
    parser.add_argument("--preview-scale", type=float, default=DEFAULT_PREVIEW_SCALE)
    return parser.parse_args()


def gst_usb_mjpeg_pipeline(args):
    return (
        f"v4l2src device={args.source} io-mode=2 ! "
        f"image/jpeg,width={args.width},height={args.height},framerate={args.fps}/1 ! "
        "nvv4l2decoder mjpeg=1 ! nvvidconv ! "
        "video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def gst_usb_yuyv_pipeline(args):
    return (
        f"v4l2src device={args.source} io-mode=2 ! "
        f"video/x-raw,format=YUY2,width={args.width},height={args.height},framerate={args.fps}/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def gst_csi_pipeline(args):
    sensor_id = int(args.source) if str(args.source).isdigit() else 0
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM),width={args.width},height={args.height},"
        f"format=NV12,framerate={args.fps}/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def open_capture(args):
    if args.backend == "raw-opencv":
        cap = cv2.VideoCapture(args.source)
    elif args.backend == "file":
        cap = cv2.VideoCapture(args.source)
    elif args.backend == "v4l2":
        source = int(args.source) if str(args.source).isdigit() else args.source
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    elif args.backend == "gst-usb-mjpeg":
        cap = cv2.VideoCapture(gst_usb_mjpeg_pipeline(args), cv2.CAP_GSTREAMER)
    elif args.backend == "gst-usb-yuyv":
        cap = cv2.VideoCapture(gst_usb_yuyv_pipeline(args), cv2.CAP_GSTREAMER)
    elif args.backend == "gst-csi":
        cap = cv2.VideoCapture(gst_csi_pipeline(args), cv2.CAP_GSTREAMER)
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


def estimate_gray(frame, estimate_width, estimate_height):
    height, width = frame.shape[:2]
    scale = min(estimate_width / width, estimate_height / height, 1.0)
    small_size = (max(2, round(width * scale)), max(2, round(height * scale)))
    if small_size == (width, height):
        small = frame
    else:
        small = cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale


def detect_features(gray):
    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_CORNERS,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=5,
    )


def deadband(value, threshold):
    return 0.0 if abs(value) < threshold else value


def estimate_motion(prev_gray, curr_gray, prev_pts, scale):
    if prev_pts is None or len(prev_pts) < MIN_FEATURES:
        prev_pts = detect_features(prev_gray)
        if prev_pts is None:
            return np.zeros(3, dtype=np.float32), None

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if curr_pts is None or status is None:
        return np.zeros(3, dtype=np.float32), None

    good = status.ravel() == 1
    if np.count_nonzero(good) < MIN_TRACKS:
        return np.zeros(3, dtype=np.float32), None

    src_pts = prev_pts[good]
    dst_pts = curr_pts[good]
    matrix, inliers = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=500,
        confidence=0.99,
    )
    next_pts = dst_pts[inliers.ravel() == 1].reshape(-1, 1, 2) if inliers is not None else dst_pts
    if matrix is None:
        return np.zeros(3, dtype=np.float32), next_pts

    dx = deadband(float(matrix[0, 2]) / max(scale, 1e-6), MOTION_DEADBAND_SHIFT)
    dy = deadband(float(matrix[1, 2]) / max(scale, 1e-6), MOTION_DEADBAND_SHIFT)
    da = deadband(float(np.arctan2(matrix[1, 0], matrix[0, 0])), MOTION_DEADBAND_ANGLE)

    if abs(dx) > MAX_SHIFT or abs(dy) > MAX_SHIFT or abs(da) > MAX_ANGLE:
        return np.zeros(3, dtype=np.float32), next_pts
    return np.array([dx, dy, da], dtype=np.float32), next_pts


def smooth_trajectory(history, sigma):
    samples = np.asarray(history, dtype=np.float32)
    if len(samples) == 1:
        return samples[0]

    distances = np.arange(len(samples) - 1, -1, -1, dtype=np.float32)
    weights = np.exp(-(distances * distances) / (2.0 * sigma * sigma))
    weights /= np.sum(weights)
    return np.sum(samples * weights[:, None], axis=0).astype(np.float32)


def clamp_correction(correction):
    correction[0] = np.clip(correction[0], -MAX_CORRECTION_SHIFT, MAX_CORRECTION_SHIFT)
    correction[1] = np.clip(correction[1], -MAX_CORRECTION_SHIFT, MAX_CORRECTION_SHIFT)
    correction[2] = np.clip(correction[2], -MAX_CORRECTION_ANGLE, MAX_CORRECTION_ANGLE)
    return correction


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


def add_label(frame, text, fps=None):
    labeled = frame.copy()
    label = text if fps is None else f"{text} | FPS {fps:.1f}"
    cv2.putText(labeled, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    return labeled


def main():
    args = parse_args()
    show_preview = not args.no_preview
    cap = open_capture(args)
    ok, prev = cap.read()
    if not ok or prev is None:
        cap.release()
        raise RuntimeError("Capture opened, but no frame was read")

    height, width = prev.shape[:2]
    capture_fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    smoothing_window = max(2, round(capture_fps * args.smoothing_seconds))
    smoothing_sigma = max(1.0, smoothing_window / 2.5)
    trajectory_history = deque([np.zeros(3, dtype=np.float32)], maxlen=smoothing_window)

    writer = None
    if args.write_output:
        writer = cv2.VideoWriter(
            args.output,
            cv2.VideoWriter_fourcc(*"mp4v"),
            capture_fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not write {args.output!r}")

    print(
        f"Opened {args.source!r} with {args.backend}: "
        f"{width}x{height} at {capture_fps:.1f} FPS, fourcc {capture_fourcc_text(cap)!r}"
    )
    print(f"Estimating motion at up to {args.estimate_width}x{args.estimate_height}")
    print(f"Smoothing window: {smoothing_window} frames, sigma {smoothing_sigma:.1f}")
    print(
        f"Crop zoom: {args.zoom:.3f}, preview {show_preview}, "
        f"preview scale {args.preview_scale:.2f}, three-panel {args.three_panel}"
    )
    print("Press q or Esc to quit.")

    prev_gray, prev_scale = estimate_gray(prev, args.estimate_width, args.estimate_height)
    prev_pts = detect_features(prev_gray)
    trajectory = np.zeros(3, dtype=np.float32)
    display_fps = None
    last_time = time.perf_counter()
    report_time = last_time
    report_frames = 0
    report_read_time = 0.0
    report_motion_time = 0.0
    report_warp_time = 0.0
    report_preview_time = 0.0

    while True:
        read_start = time.perf_counter()
        ok, frame = cap.read()
        read_elapsed = time.perf_counter() - read_start
        if not ok or frame is None:
            break

        motion_start = time.perf_counter()
        curr_gray, curr_scale = estimate_gray(frame, args.estimate_width, args.estimate_height)
        motion, prev_pts = estimate_motion(prev_gray, curr_gray, prev_pts, min(prev_scale, curr_scale))

        trajectory += motion
        trajectory_history.append(trajectory.copy())
        correction = smooth_trajectory(trajectory_history, smoothing_sigma) - trajectory
        correction = clamp_correction(correction)
        motion_elapsed = time.perf_counter() - motion_start

        warp_start = time.perf_counter()
        output_frame = cv2.warpAffine(
            frame,
            warp_matrix(correction, width, height, args.zoom),
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        warp_elapsed = time.perf_counter() - warp_start

        if writer is not None:
            writer.write(output_frame)

        now = time.perf_counter()
        instant_fps = 1.0 / max(now - last_time, 1e-6)
        display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
        last_time = now

        preview_start = time.perf_counter()
        if show_preview:
            if args.three_panel:
                border_check = cv2.warpAffine(
                    frame,
                    warp_matrix(correction, width, height),
                    (width, height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                preview = cv2.hconcat(
                    [
                        add_label(frame, "raw", display_fps),
                        add_label(border_check, "border check"),
                        add_label(output_frame, "stabilized"),
                    ]
                )
                if preview.shape[1] > 1920:
                    preview = cv2.resize(preview, (preview.shape[1] // 2, preview.shape[0] // 2))
            else:
                preview = add_label(output_frame, "stabilized", display_fps)
            if args.preview_scale != 1.0:
                scaled_size = (
                    max(1, round(preview.shape[1] * args.preview_scale)),
                    max(1, round(preview.shape[0] * args.preview_scale)),
                )
                preview = cv2.resize(preview, scaled_size, interpolation=cv2.INTER_AREA)
            cv2.imshow("jetson stabilization", preview)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        preview_elapsed = time.perf_counter() - preview_start

        if args.fps_report:
            report_frames += 1
            report_read_time += read_elapsed
            report_motion_time += motion_elapsed
            report_warp_time += warp_elapsed
            report_preview_time += preview_elapsed
            report_now = time.perf_counter()
            if report_now - report_time >= 1.0:
                actual_fps = report_frames / max(report_now - report_time, 1e-6)
                read_ms = 1000.0 * report_read_time / max(report_frames, 1)
                motion_ms = 1000.0 * report_motion_time / max(report_frames, 1)
                warp_ms = 1000.0 * report_warp_time / max(report_frames, 1)
                preview_ms = 1000.0 * report_preview_time / max(report_frames, 1)
                print(
                    f"actual FPS {actual_fps:.1f} | read {read_ms:.1f} ms | "
                    f"motion {motion_ms:.1f} ms | warp {warp_ms:.1f} ms | preview {preview_ms:.1f} ms"
                )
                report_time = report_now
                report_frames = 0
                report_read_time = 0.0
                report_motion_time = 0.0
                report_warp_time = 0.0
                report_preview_time = 0.0

        prev_gray = curr_gray
        prev_scale = curr_scale

    cap.release()
    if writer is not None:
        writer.release()
    if show_preview:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
