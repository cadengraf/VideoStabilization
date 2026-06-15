import csv
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2
import yaml


CONFIG_FILE = "jetson_config.yaml"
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
DEFAULT_CENTER_IGNORE_FRACTION = 0.48
DEFAULT_ZOOM_SMOOTHING = 0.96

MIN_FEATURES = 60
MAX_CORNERS = 220
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 16
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 2
FB_ERROR_LIMIT = 1.4
MIN_TRACKS = 12

MOTION_DEADBAND_SHIFT = 0.25
MOTION_DEADBAND_ANGLE = 0.001
MAX_SHIFT = 120
MAX_ANGLE = 0.35
MAX_CORRECTION_SHIFT = 80
MAX_CORRECTION_ANGLE = 0.25
MAX_ADAPTIVE_ZOOM = 1.24
ZOOM_PADDING = 8

PRESETS = {
    "low-latency": {
        "estimate_width": 256,
        "estimate_height": 144,
        "smoothing_seconds": 0.32,
        "zoom": 1.03,
    },
    "balanced": {
        "estimate_width": DEFAULT_ESTIMATE_WIDTH,
        "estimate_height": DEFAULT_ESTIMATE_HEIGHT,
        "smoothing_seconds": DEFAULT_SMOOTHING_SECONDS,
        "zoom": DEFAULT_ZOOM,
    },
    "stable": {
        "estimate_width": 480,
        "estimate_height": 270,
        "smoothing_seconds": 0.9,
        "zoom": 1.08,
    },
}

DEFAULT_CONFIG = {
    "source": DEFAULT_SOURCE,
    "backend": DEFAULT_BACKEND,
    "width": DEFAULT_WIDTH,
    "height": DEFAULT_HEIGHT,
    "fps": DEFAULT_FPS,
    "fourcc": DEFAULT_FOURCC,
    "buffer_size": None,
    "preset": "balanced",
    "estimate_width": None,
    "estimate_height": None,
    "zoom": None,
    "smoothing_seconds": None,
    "fb_check": False,
    "background_mask": False,
    "center_ignore_fraction": DEFAULT_CENTER_IGNORE_FRACTION,
    "fb_error_limit": FB_ERROR_LIMIT,
    "adaptive_zoom": False,
    "max_zoom": MAX_ADAPTIVE_ZOOM,
    "zoom_smoothing": DEFAULT_ZOOM_SMOOTHING,
    "redetect_each_frame": False,
    "warp_interpolation": "linear",
    "metrics_csv": "",
    "output": "jetson_stabilized.mp4",
    "write_output": False,
    "show_preview": True,
    "three_panel": False,
    "fps_report": False,
    "preview_scale": DEFAULT_PREVIEW_SCALE,
}


def load_config(path):
    config = DEFAULT_CONFIG.copy()
    config_path = Path(path)
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as config_file:
            user_config = yaml.safe_load(config_file) or {}
        if not isinstance(user_config, dict):
            raise ValueError(f"Config {config_path} must contain a YAML mapping")
        unknown = sorted(set(user_config) - set(config))
        if unknown:
            raise ValueError(f"Unknown config keys in {config_path}: {', '.join(unknown)}")
        config.update(user_config)
    else:
        print(f"Config {str(config_path)!r} not found; using built-in defaults")

    preset_name = config["preset"]
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; choose one of {sorted(PRESETS)}")
    for key, value in PRESETS[preset_name].items():
        if config[key] is None:
            config[key] = value

    if config["warp_interpolation"] not in ("linear", "lanczos"):
        raise ValueError("warp_interpolation must be 'linear' or 'lanczos'")
    return SimpleNamespace(**config)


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
        if args.buffer_size is not None:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, args.buffer_size)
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


def feature_mask(gray, center_ignore_fraction):
    if center_ignore_fraction <= 0.0:
        return None

    height, width = gray.shape[:2]
    ignore_width = round(width * min(center_ignore_fraction, 0.95))
    ignore_height = round(height * min(center_ignore_fraction, 0.95))
    left = (width - ignore_width) // 2
    top = (height - ignore_height) // 2

    mask = np.full((height, width), 255, dtype=np.uint8)
    mask[top : top + ignore_height, left : left + ignore_width] = 0
    return mask


def detect_features(gray, mask=None):
    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_CORNERS,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=5,
        mask=mask,
    )


def deadband(value, threshold):
    return 0.0 if abs(value) < threshold else value


def estimate_motion(prev_gray, curr_gray, prev_pts, scale, args):
    if args.redetect_each_frame:
        prev_pts = None

    if prev_pts is None or len(prev_pts) < MIN_FEATURES:
        mask = feature_mask(prev_gray, args.center_ignore_fraction) if args.background_mask else None
        prev_pts = detect_features(prev_gray, mask)
        if prev_pts is None:
            return np.zeros(3, dtype=np.float32), None, 0, 0, 0.0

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
        return np.zeros(3, dtype=np.float32), None, 0, 0, 0.0

    good = status.ravel() == 1
    fb_error_mean = 0.0
    if args.fb_check:
        back_pts, back_status, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray,
            prev_gray,
            curr_pts,
            None,
            winSize=LK_WIN_SIZE,
            maxLevel=LK_MAX_LEVEL,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if back_pts is None or back_status is None:
            return np.zeros(3, dtype=np.float32), None, 0, 0, 0.0
        fb_error = np.linalg.norm(prev_pts - back_pts, axis=2).ravel()
        good &= (back_status.ravel() == 1) & (fb_error < args.fb_error_limit)
        if np.any(good):
            fb_error_mean = float(np.mean(fb_error[good]))

    track_count = int(np.count_nonzero(good))
    if track_count < MIN_TRACKS:
        return np.zeros(3, dtype=np.float32), None, track_count, 0, fb_error_mean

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
    inlier_count = int(np.sum(inliers)) if inliers is not None else track_count
    next_pts = dst_pts[inliers.ravel() == 1].reshape(-1, 1, 2) if inliers is not None else dst_pts
    if matrix is None:
        return np.zeros(3, dtype=np.float32), next_pts, track_count, inlier_count, fb_error_mean

    dx = deadband(float(matrix[0, 2]) / max(scale, 1e-6), MOTION_DEADBAND_SHIFT)
    dy = deadband(float(matrix[1, 2]) / max(scale, 1e-6), MOTION_DEADBAND_SHIFT)
    da = deadband(float(np.arctan2(matrix[1, 0], matrix[0, 0])), MOTION_DEADBAND_ANGLE)

    if abs(dx) > MAX_SHIFT or abs(dy) > MAX_SHIFT or abs(da) > MAX_ANGLE:
        return np.zeros(3, dtype=np.float32), next_pts, track_count, inlier_count, fb_error_mean
    return np.array([dx, dy, da], dtype=np.float32), next_pts, track_count, inlier_count, fb_error_mean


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


def required_zoom_for_correction(correction, width, height):
    dx, dy, da = np.abs(correction)
    cos_a = abs(np.cos(da))
    sin_a = abs(np.sin(da))
    margin_x = dx + (sin_a * height * 0.5) + ((1.0 - cos_a) * width * 0.5) + ZOOM_PADDING
    margin_y = dy + (sin_a * width * 0.5) + ((1.0 - cos_a) * height * 0.5) + ZOOM_PADDING
    margin_x = min((width / 2) - 1, float(margin_x))
    margin_y = min((height / 2) - 1, float(margin_y))
    zoom_x = width / max(2, width - (2 * margin_x))
    zoom_y = height / max(2, height - (2 * margin_y))
    return max(zoom_x, zoom_y)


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


def warp_interpolation_flag(name):
    if name == "lanczos":
        return cv2.INTER_LANCZOS4
    return cv2.INTER_LINEAR


def open_metrics_writer(path):
    if not path:
        return None, None

    metrics_file = open(path, "w", newline="")
    fields = [
        "frame",
        "timestamp_s",
        "fps",
        "read_ms",
        "motion_ms",
        "warp_ms",
        "preview_ms",
        "track_count",
        "inlier_count",
        "inlier_ratio",
        "fb_error_mean",
        "motion_dx",
        "motion_dy",
        "motion_da",
        "correction_dx",
        "correction_dy",
        "correction_da",
        "zoom",
        "raw_motion_norm",
        "correction_norm",
    ]
    writer = csv.DictWriter(metrics_file, fieldnames=fields)
    writer.writeheader()
    return metrics_file, writer


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else CONFIG_FILE
    args = load_config(config_path)
    show_preview = args.show_preview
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

    metrics_file, metrics_writer = open_metrics_writer(args.metrics_csv)

    print(
        f"Opened {args.source!r} with {args.backend}: "
        f"{width}x{height} at {capture_fps:.1f} FPS, fourcc {capture_fourcc_text(cap)!r}"
    )
    print(f"Preset: {args.preset}")
    print(f"Estimating motion at up to {args.estimate_width}x{args.estimate_height}")
    print(f"Smoothing window: {smoothing_window} frames, sigma {smoothing_sigma:.1f}")
    print(
        f"Crop zoom: {args.zoom:.3f}, preview {show_preview}, "
        f"preview scale {args.preview_scale:.2f}, three-panel {args.three_panel}"
    )
    print(
        f"Robust tracking: fb-check {args.fb_check}, "
        f"background-mask {args.background_mask}, adaptive-zoom {args.adaptive_zoom}"
    )
    print(
        f"Quality options: redetect-each-frame {args.redetect_each_frame}, "
        f"warp-interpolation {args.warp_interpolation}, zoom-smoothing {args.zoom_smoothing:.2f}"
    )
    if args.metrics_csv:
        print(f"Writing per-frame metrics to {args.metrics_csv!r}")
    print(f"Config: {config_path!r}")
    print("Press q or Esc to quit.")

    prev_gray, prev_scale = estimate_gray(prev, args.estimate_width, args.estimate_height)
    initial_mask = feature_mask(prev_gray, args.center_ignore_fraction) if args.background_mask else None
    prev_pts = detect_features(prev_gray, initial_mask)
    trajectory = np.zeros(3, dtype=np.float32)
    display_fps = None
    last_time = time.perf_counter()
    start_time = last_time
    frame_index = 0
    report_time = last_time
    report_frames = 0
    report_read_time = 0.0
    report_motion_time = 0.0
    report_warp_time = 0.0
    report_preview_time = 0.0
    total_frames = 0
    total_fps = 0.0
    total_tracks = 0
    total_inliers = 0
    raw_motion_norms = []
    correction_norms = []
    smoothed_zoom = args.zoom
    interpolation = warp_interpolation_flag(args.warp_interpolation)

    while True:
        read_start = time.perf_counter()
        ok, frame = cap.read()
        read_elapsed = time.perf_counter() - read_start
        if not ok or frame is None:
            break

        motion_start = time.perf_counter()
        curr_gray, curr_scale = estimate_gray(frame, args.estimate_width, args.estimate_height)
        motion, prev_pts, track_count, inlier_count, fb_error_mean = estimate_motion(
            prev_gray,
            curr_gray,
            prev_pts,
            min(prev_scale, curr_scale),
            args,
        )

        trajectory += motion
        trajectory_history.append(trajectory.copy())
        correction = smooth_trajectory(trajectory_history, smoothing_sigma) - trajectory
        correction = clamp_correction(correction)
        motion_elapsed = time.perf_counter() - motion_start

        target_zoom = args.zoom
        if args.adaptive_zoom:
            target_zoom = min(args.max_zoom, max(args.zoom, required_zoom_for_correction(correction, width, height)))
            if target_zoom >= smoothed_zoom:
                smoothed_zoom = target_zoom
            else:
                zoom_smoothing = min(max(args.zoom_smoothing, 0.0), 0.999)
                smoothed_zoom = (zoom_smoothing * smoothed_zoom) + ((1.0 - zoom_smoothing) * target_zoom)
        else:
            smoothed_zoom = args.zoom

        warp_start = time.perf_counter()
        output_frame = cv2.warpAffine(
            frame,
            warp_matrix(correction, width, height, smoothed_zoom),
            (width, height),
            flags=interpolation,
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

        raw_motion_norm = float(np.linalg.norm(motion[:2]))
        correction_norm = float(np.linalg.norm(correction[:2]))
        raw_motion_norms.append(raw_motion_norm)
        correction_norms.append(correction_norm)
        total_frames += 1
        total_fps += display_fps if display_fps is not None else 0.0
        total_tracks += track_count
        total_inliers += inlier_count

        if metrics_writer is not None:
            inlier_ratio = inlier_count / max(track_count, 1)
            metrics_writer.writerow(
                {
                    "frame": frame_index,
                    "timestamp_s": f"{now - start_time:.6f}",
                    "fps": f"{display_fps:.3f}",
                    "read_ms": f"{1000.0 * read_elapsed:.3f}",
                    "motion_ms": f"{1000.0 * motion_elapsed:.3f}",
                    "warp_ms": f"{1000.0 * warp_elapsed:.3f}",
                    "preview_ms": f"{1000.0 * preview_elapsed:.3f}",
                    "track_count": track_count,
                    "inlier_count": inlier_count,
                    "inlier_ratio": f"{inlier_ratio:.4f}",
                    "fb_error_mean": f"{fb_error_mean:.4f}",
                    "motion_dx": f"{motion[0]:.4f}",
                    "motion_dy": f"{motion[1]:.4f}",
                    "motion_da": f"{motion[2]:.6f}",
                    "correction_dx": f"{correction[0]:.4f}",
                    "correction_dy": f"{correction[1]:.4f}",
                    "correction_da": f"{correction[2]:.6f}",
                    "zoom": f"{smoothed_zoom:.5f}",
                    "raw_motion_norm": f"{raw_motion_norm:.4f}",
                    "correction_norm": f"{correction_norm:.4f}",
                }
            )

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
                compute_ms = motion_ms + warp_ms + preview_ms
                compute_fps = 1000.0 / max(compute_ms, 1e-6)
                print(
                    f"actual FPS {actual_fps:.1f} | read {read_ms:.1f} ms | "
                    f"compute FPS {compute_fps:.1f} | motion {motion_ms:.1f} ms | "
                    f"warp {warp_ms:.1f} ms | preview {preview_ms:.1f} ms"
                )
                report_time = report_now
                report_frames = 0
                report_read_time = 0.0
                report_motion_time = 0.0
                report_warp_time = 0.0
                report_preview_time = 0.0

        prev_gray = curr_gray
        prev_scale = curr_scale
        frame_index += 1

    cap.release()
    if writer is not None:
        writer.release()
    if metrics_file is not None:
        metrics_file.close()
    if show_preview:
        cv2.destroyAllWindows()

    if total_frames:
        mean_fps = total_fps / total_frames
        mean_tracks = total_tracks / total_frames
        mean_inliers = total_inliers / total_frames
        mean_raw_motion = float(np.mean(raw_motion_norms))
        mean_correction = float(np.mean(correction_norms))
        print(
            f"Run summary: frames {total_frames}, mean FPS {mean_fps:.1f}, "
            f"mean tracks {mean_tracks:.1f}, mean inliers {mean_inliers:.1f}"
        )
        print(
            f"Mean raw translation {mean_raw_motion:.2f} px/frame, "
            f"mean applied correction {mean_correction:.2f} px/frame"
        )


if __name__ == "__main__":
    main()
