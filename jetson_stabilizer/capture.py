from __future__ import annotations

import threading
from math import isfinite
from pathlib import Path
from time import monotonic, perf_counter
from typing import Optional, Tuple

import cv2

from .config import CaptureConfig, RuntimeConfig


def has_gstreamer() -> bool:
    for line in cv2.getBuildInformation().splitlines():
        if "GStreamer:" in line:
            return "YES" in line
    return False


def is_jetson() -> bool:
    """Return whether NVIDIA's Tegra userspace is present on this host."""
    if Path("/etc/nv_tegra_release").is_file():
        return True
    compatible = Path("/proc/device-tree/compatible")
    try:
        return compatible.is_file() and b"nvidia,tegra" in compatible.read_bytes()
    except OSError:
        return False


def capture_fourcc(capture: cv2.VideoCapture) -> str:
    value = int(capture.get(cv2.CAP_PROP_FOURCC))
    if value <= 0:
        return "unknown"
    return "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4))


def _source_value(source: str):
    return int(source) if str(source).isdigit() else source


def lock_camera_focus(capture: cv2.VideoCapture) -> bool:
    """Disable continuous autofocus while preserving its current position.

    Many USB cameras interpret a nearby hand as a focus request. The resulting
    lens motion changes background scale and cannot be corrected reliably by a
    geometric stabilizer. Unsupported cameras simply return ``False``.
    """
    if not hasattr(cv2, "CAP_PROP_AUTOFOCUS") or not hasattr(capture, "set"):
        return False
    focus = None
    if hasattr(cv2, "CAP_PROP_FOCUS"):
        value = float(capture.get(cv2.CAP_PROP_FOCUS))
        if value > 0.0:
            focus = value
    changed = bool(capture.set(cv2.CAP_PROP_AUTOFOCUS, 0.0))
    if changed and focus is not None:
        capture.set(cv2.CAP_PROP_FOCUS, focus)
    current = float(capture.get(cv2.CAP_PROP_AUTOFOCUS))
    return bool(changed and isfinite(current) and current < 0.5)


def _usb_mjpeg_pipeline(config: CaptureConfig) -> str:
    return (
        f"v4l2src device={config.source} io-mode=2 ! "
        f"image/jpeg,width={config.width},height={config.height},"
        f"framerate={round(config.fps)}/1 ! "
        "nvv4l2decoder mjpeg=1 ! nvvidconv ! "
        "video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def _usb_yuyv_pipeline(config: CaptureConfig) -> str:
    return (
        f"v4l2src device={config.source} io-mode=2 ! "
        f"video/x-raw,format=YUY2,width={config.width},height={config.height},"
        f"framerate={round(config.fps)}/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def _csi_pipeline(config: CaptureConfig) -> str:
    sensor = int(config.source) if str(config.source).isdigit() else 0
    return (
        f"nvarguscamerasrc sensor-id={sensor} ! "
        f"video/x-raw(memory:NVMM),width={config.width},height={config.height},"
        f"format=NV12,framerate={round(config.fps)}/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def resolve_backend(config: CaptureConfig) -> str:
    if config.backend != "auto":
        return config.backend
    source = str(config.source)
    if "://" in source:
        return "opencv"
    if source.isdigit() or source.startswith("/dev/video"):
        return "v4l2" if hasattr(cv2, "CAP_V4L2") else "opencv"
    # Linux cameras have an integer index or /dev/video* path. Every other
    # local source is a file, including a mistyped path that does not exist.
    return "file"


def open_capture(config: CaptureConfig) -> Tuple[cv2.VideoCapture, str]:
    backend = resolve_backend(config)
    source = _source_value(config.source)
    if backend == "file" and not Path(str(source)).is_file():
        raise FileNotFoundError(
            f"Video file does not exist: {Path(str(source)).expanduser()}"
        )
    if backend in {"gst-usb-mjpeg", "gst-usb-yuyv", "gst-csi"}:
        if not has_gstreamer():
            raise RuntimeError(
                "This OpenCV build has no GStreamer support. On Jetson, use the "
                "JetPack system OpenCV build or select backend: v4l2."
            )
        pipeline = {
            "gst-usb-mjpeg": _usb_mjpeg_pipeline,
            "gst-usb-yuyv": _usb_yuyv_pipeline,
            "gst-csi": _csi_pipeline,
        }[backend](config)
        capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    elif backend == "v4l2":
        capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    elif backend in {"opencv", "file"}:
        capture = cv2.VideoCapture(source)
    else:
        raise ValueError(f"Unsupported backend: {backend!r}")

    if backend not in {"file", "gst-usb-mjpeg", "gst-usb-yuyv", "gst-csi"}:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
        capture.set(cv2.CAP_PROP_FPS, config.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, config.buffer_size)
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open source {config.source!r} with backend {backend!r}"
        )
    return capture, backend


class DirectCapture:
    def __init__(self, capture: cv2.VideoCapture):
        self.capture = capture
        self.sequence = 0

    def read(self) -> Tuple[bool, object, float, int, float]:
        start = perf_counter()
        ok, frame = self.capture.read()
        elapsed_ms = (perf_counter() - start) * 1000.0
        self.sequence += int(bool(ok))
        return ok, frame, monotonic(), self.sequence, elapsed_ms

    def release(self) -> None:
        self.capture.release()


class LatestFrameCapture:
    """One-element capture queue: minimizes live latency and preserves timestamps."""

    def __init__(self, capture: cv2.VideoCapture):
        self.capture = capture
        self.condition = threading.Condition()
        self.frame = None
        self.timestamp = 0.0
        self.sequence = 0
        self.delivered_sequence = 0
        self.read_ms = 0.0
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self) -> None:
        while self.running:
            start = perf_counter()
            ok, frame = self.capture.read()
            elapsed_ms = (perf_counter() - start) * 1000.0
            timestamp = monotonic()
            with self.condition:
                if not ok or frame is None:
                    self.running = False
                    self.condition.notify_all()
                    return
                self.frame = frame
                self.timestamp = timestamp
                self.read_ms = elapsed_ms
                self.sequence += 1
                self.condition.notify_all()

    def read(self) -> Tuple[bool, object, float, int, float]:
        with self.condition:
            while self.running and self.sequence <= self.delivered_sequence:
                self.condition.wait(timeout=0.5)
            if self.frame is None or (
                not self.running and self.sequence <= self.delivered_sequence
            ):
                return False, None, monotonic(), self.delivered_sequence, 0.0
            self.delivered_sequence = self.sequence
            return (
                True,
                self.frame.copy(),
                self.timestamp,
                self.sequence,
                self.read_ms,
            )

    def release(self) -> None:
        self.running = False
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=1.0)
        self.capture.release()


def make_reader(
    capture: cv2.VideoCapture,
    config: CaptureConfig,
    resolved_backend: str,
):
    if config.threaded and resolved_backend != "file":
        return LatestFrameCapture(capture)
    return DirectCapture(capture)


def open_writer(
    path: str,
    runtime: RuntimeConfig,
    width: int,
    height: int,
    fps: float,
) -> Tuple[Optional[cv2.VideoWriter], str]:
    if not path:
        return None, "disabled"
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    path = str(output_path)

    use_gstreamer = runtime.output_backend == "gstreamer" or (
        runtime.output_backend == "auto" and is_jetson() and has_gstreamer()
    )
    if use_gstreamer:
        pipeline = (
            "appsrc is-live=true format=time ! videoconvert ! "
            "video/x-raw,format=I420 ! "
            f"nvv4l2h264enc bitrate={runtime.output_bitrate} "
            "insert-sps-pps=true ! h264parse ! qtmux ! "
            f"filesink location={path} sync=false"
        )
        writer = cv2.VideoWriter(
            pipeline,
            cv2.CAP_GSTREAMER,
            0,
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, "gstreamer-h264"
        if runtime.output_backend == "gstreamer":
            raise RuntimeError("Could not open the NVIDIA GStreamer H.264 writer")

    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output video {path!r}")
    return writer, "opencv-mp4v"
