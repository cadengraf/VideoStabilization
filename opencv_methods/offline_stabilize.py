import time
from pathlib import Path

import cv2
import numpy as np


SOURCE = "peepo_video3.mp4"
BACKEND = "file"  # file or v4l2

CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
CAPTURE_FPS = 30
CAPTURE_FOURCC = "MJPG"
RECORD_SECONDS = 12
RAW_CAMERA_FILE = "usb_raw_capture.mp4"

OUTPUT_FILE = "offline_stabilized.mp4"
WRITE_SIDE_BY_SIDE = True
SIDE_BY_SIDE_FILE = "offline_side_by_side.mp4"

ESTIMATE_WIDTH = 640
ESTIMATE_HEIGHT = 360

MAX_CORNERS = 500
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 16
LK_WIN_SIZE = (23, 23)
LK_MAX_LEVEL = 3
FB_ERROR_LIMIT = 1.2
MIN_TRACKS = 18

USE_BACKGROUND_FEATURE_MASK = True
CENTER_IGNORE_FRACTION = 0.48

RANSAC_THRESHOLD = 2.4
RANSAC_ITERS = 1200
MAX_SHIFT = 160
MAX_ANGLE = 0.45

SMOOTHING_RADIUS = 30
SMOOTHING_SIGMA = 14.0

MIN_CROP_ZOOM = 1.04
MAX_CROP_ZOOM = 1.45
CROP_PADDING = 10

OUTPUT_SCALE = 1.0


def open_capture(source, backend):
    if backend == "file":
        cap = cv2.VideoCapture(source)
    elif backend == "v4l2":
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAPTURE_FOURCC))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        raise ValueError(f"Unknown BACKEND: {backend}")

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {source!r} with backend {backend!r}")
    return cap


def record_usb_clip():
    cap = open_capture(SOURCE, "v4l2")
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError("USB camera opened, but no frame was read")

    height, width = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or CAPTURE_FPS
    writer = cv2.VideoWriter(
        RAW_CAMERA_FILE,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not write {RAW_CAMERA_FILE!r}")

    print(f"Recording {RECORD_SECONDS}s from {SOURCE!r} to {RAW_CAMERA_FILE!r}")
    deadline = time.perf_counter() + RECORD_SECONDS
    while time.perf_counter() < deadline:
        if ok and frame is not None:
            writer.write(frame)
        ok, frame = cap.read()

    cap.release()
    writer.release()
    return RAW_CAMERA_FILE


def estimate_gray(frame):
    height, width = frame.shape[:2]
    scale = min(ESTIMATE_WIDTH / width, ESTIMATE_HEIGHT / height, 1.0)
    estimate_size = (max(2, round(width * scale)), max(2, round(height * scale)))
    if estimate_size == (width, height):
        small = frame
    else:
        small = cv2.resize(frame, estimate_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale


def feature_mask(gray):
    if not USE_BACKGROUND_FEATURE_MASK:
        return None

    height, width = gray.shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    ignore_width = round(width * CENTER_IGNORE_FRACTION)
    ignore_height = round(height * CENTER_IGNORE_FRACTION)
    left = (width - ignore_width) // 2
    top = (height - ignore_height) // 2
    mask[top : top + ignore_height, left : left + ignore_width] = 0
    return mask


def estimate_motion(prev_gray, curr_gray, scale):
    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=MAX_CORNERS,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=5,
        mask=feature_mask(prev_gray),
    )
    if prev_pts is None:
        return np.zeros(3, dtype=np.float32), 0

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.02),
    )
    if curr_pts is None or status is None:
        return np.zeros(3, dtype=np.float32), 0

    back_pts, back_status, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray,
        prev_gray,
        curr_pts,
        None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.02),
    )
    if back_pts is None or back_status is None:
        return np.zeros(3, dtype=np.float32), 0

    fb_error = np.linalg.norm(prev_pts - back_pts, axis=2).ravel()
    good = (status.ravel() == 1) & (back_status.ravel() == 1) & (fb_error < FB_ERROR_LIMIT)
    track_count = int(np.count_nonzero(good))
    if track_count < MIN_TRACKS:
        return np.zeros(3, dtype=np.float32), track_count

    matrix, inliers = cv2.estimateAffinePartial2D(
        prev_pts[good],
        curr_pts[good],
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=RANSAC_ITERS,
        confidence=0.995,
    )
    if matrix is None or inliers is None or int(np.sum(inliers)) < MIN_TRACKS:
        return np.zeros(3, dtype=np.float32), track_count

    dx = float(matrix[0, 2]) / max(scale, 1e-6)
    dy = float(matrix[1, 2]) / max(scale, 1e-6)
    da = float(np.arctan2(matrix[1, 0], matrix[0, 0]))

    if abs(dx) > MAX_SHIFT or abs(dy) > MAX_SHIFT or abs(da) > MAX_ANGLE:
        return np.zeros(3, dtype=np.float32), track_count
    return np.array([dx, dy, da], dtype=np.float32), track_count


def gaussian_kernel(radius, sigma):
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / np.sum(kernel)


def smooth_trajectory(trajectory):
    if len(trajectory) == 0:
        return trajectory

    kernel = gaussian_kernel(SMOOTHING_RADIUS, SMOOTHING_SIGMA)
    smoothed = np.empty_like(trajectory)
    for axis in range(trajectory.shape[1]):
        padded = np.pad(trajectory[:, axis], SMOOTHING_RADIUS, mode="edge")
        smoothed[:, axis] = np.convolve(padded, kernel, mode="valid")
    return smoothed.astype(np.float32)


def warp_matrix(correction, width, height, zoom):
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


def required_crop_zoom(corrections, width, height):
    if len(corrections) == 0:
        return MIN_CROP_ZOOM

    abs_corrections = np.abs(corrections)
    dx = abs_corrections[:, 0]
    dy = abs_corrections[:, 1]
    da = abs_corrections[:, 2]
    cos_a = np.abs(np.cos(da))
    sin_a = np.abs(np.sin(da))

    margin_x = dx + (sin_a * height * 0.5) + ((1.0 - cos_a) * width * 0.5) + CROP_PADDING
    margin_y = dy + (sin_a * width * 0.5) + ((1.0 - cos_a) * height * 0.5) + CROP_PADDING
    margin_x = min((width / 2) - 1, float(np.max(margin_x)))
    margin_y = min((height / 2) - 1, float(np.max(margin_y)))

    zoom_x = width / max(2, width - (2 * margin_x))
    zoom_y = height / max(2, height - (2 * margin_y))
    return min(MAX_CROP_ZOOM, max(MIN_CROP_ZOOM, zoom_x, zoom_y))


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


def pass_one(input_file):
    cap = open_capture(input_file, "file")
    ok, prev = cap.read()
    if not ok or prev is None:
        cap.release()
        raise RuntimeError(f"No frames read from {input_file!r}")

    height, width = prev.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or CAPTURE_FPS
    prev_gray, prev_scale = estimate_gray(prev)
    motions = []
    track_counts = []
    frame_count = 1

    print("Pass 1: estimating motion")
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        curr_gray, curr_scale = estimate_gray(frame)
        motion, tracks = estimate_motion(prev_gray, curr_gray, min(prev_scale, curr_scale))
        motions.append(motion)
        track_counts.append(tracks)

        prev_gray = curr_gray
        prev_scale = curr_scale
        frame_count += 1
        if frame_count % 120 == 0:
            print(f"  estimated {frame_count} frames")

    cap.release()
    return np.asarray(motions, dtype=np.float32), track_counts, width, height, fps, frame_count


def output_size(width, height):
    return round(width * OUTPUT_SCALE), round(height * OUTPUT_SCALE)


def maybe_scale(frame):
    if OUTPUT_SCALE == 1.0:
        return frame
    width, height = output_size(frame.shape[1], frame.shape[0])
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LANCZOS4)


def pass_two(input_file, corrections, crop_zoom, width, height, fps):
    cap = open_capture(input_file, "file")
    out_width, out_height = output_size(width, height)
    writer = cv2.VideoWriter(
        OUTPUT_FILE,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_width, out_height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not write {OUTPUT_FILE!r}")

    compare_writer = None
    if WRITE_SIDE_BY_SIDE:
        compare_writer = cv2.VideoWriter(
            SIDE_BY_SIDE_FILE,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (out_width * 2, out_height),
        )
        if not compare_writer.isOpened():
            writer.release()
            cap.release()
            raise RuntimeError(f"Could not write {SIDE_BY_SIDE_FILE!r}")

    print("Pass 2: rendering stabilized video")
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        correction = corrections[min(frame_index, len(corrections) - 1)]
        stabilized = cv2.warpAffine(
            frame,
            warp_matrix(correction, width, height, crop_zoom),
            (width, height),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        output_frame = maybe_scale(stabilized)
        writer.write(output_frame)

        if compare_writer is not None:
            original = maybe_scale(frame)
            compare_writer.write(
                cv2.hconcat(
                    [
                        add_label(original, "original"),
                        add_label(output_frame, "offline stabilized"),
                    ]
                )
            )

        frame_index += 1
        if frame_index % 120 == 0:
            print(f"  rendered {frame_index} frames")

    cap.release()
    writer.release()
    if compare_writer is not None:
        compare_writer.release()


def main():
    input_file = record_usb_clip() if BACKEND == "v4l2" else SOURCE
    if not Path(input_file).exists():
        raise FileNotFoundError(input_file)

    motions, track_counts, width, height, fps, frame_count = pass_one(input_file)
    trajectory = np.cumsum(motions, axis=0)
    smoothed = smooth_trajectory(trajectory)
    corrections = smoothed - trajectory
    corrections = np.vstack([np.zeros((1, 3), dtype=np.float32), corrections])
    crop_zoom = required_crop_zoom(corrections, width, height)
    median_tracks = int(np.median(track_counts)) if track_counts else 0

    print(f"Input: {input_file!r}")
    print(f"Frames: {frame_count}, size: {width}x{height}, fps: {fps:.1f}")
    print(f"Median accepted tracks: {median_tracks}")
    print(f"Full-video crop zoom: {crop_zoom:.3f}x")
    print(f"Output: {OUTPUT_FILE!r}")
    if WRITE_SIDE_BY_SIDE:
        print(f"Side by side: {SIDE_BY_SIDE_FILE!r}")

    pass_two(input_file, corrections, crop_zoom, width, height, fps)


if __name__ == "__main__":
    main()
