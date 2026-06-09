"""Helpers for opening file, device, and stream video sources."""

from pathlib import Path
import threading
import time
import os
import sys

import cv2
import numpy as np


def _parse_video_device_index(video_path):
    """Parse a video device index from a /dev/videoN path."""
    stripped = str(video_path).strip()
    if stripped.startswith("/dev/video"):
        suffix = stripped[len("/dev/video") :]
        if suffix.isdigit():
            return int(suffix)
    return None


def _find_available_video_device():
    """Return the first usable video device path or index, if any."""
    dev_dir = Path("/dev")
    if dev_dir.exists():
        for device in sorted(dev_dir.glob("video*")):
            if not device.exists():
                continue
            capture = cv2.VideoCapture(str(device))
            if capture.isOpened():
                capture.release()
                return str(device)
    for index in range(10):
        capture = cv2.VideoCapture(index)
        if capture.isOpened():
            capture.release()
            return index
    return None


def resolve_video_source(video_path):
    """Normalize a file path, camera device, webcam index, or stream URL."""
    source = video_path
    capture_arg = video_path

    if isinstance(video_path, str):
        stripped = video_path.strip()
        if stripped.lower() == "webcam":
            capture_arg = 0
            source = "webcam:0"
        elif "://" in stripped:
            source = stripped
            capture_arg = stripped
        elif stripped.startswith("/dev/video"):
            if Path(stripped).exists():
                source = stripped
                capture_arg = stripped
            else:
                device_index = _parse_video_device_index(stripped)
                if device_index is not None:
                    capture = cv2.VideoCapture(device_index)
                    if capture.isOpened():
                        capture.release()
                        source = f"webcam:{device_index}"
                        capture_arg = device_index
                    else:
                        fallback = _find_available_video_device()
                        if fallback is not None:
                            source = f"webcam:{fallback}" if isinstance(fallback, int) else str(fallback)
                            capture_arg = fallback
                        else:
                            source = stripped
                            capture_arg = stripped
                else:
                    fallback = _find_available_video_device()
                    if fallback is not None:
                        source = f"webcam:{fallback}" if isinstance(fallback, int) else str(fallback)
                        capture_arg = fallback
                    else:
                        source = stripped
                        capture_arg = stripped
        else:
            try:
                capture_arg = int(stripped)
                source = f"webcam:{capture_arg}"
            except ValueError:
                source = Path(video_path).expanduser().resolve()
                capture_arg = str(source)
    return source, capture_arg


def _gstreamer_rtsp_pipelines(url, appsink="appsink max-buffers=5 drop=true sync=false"):
    return [
        (
            f"rtspsrc location={url} latency=0 protocols=tcp ! "
            "rtph264depay ! h264parse ! avdec_h264 ! "
            "videoscale ! videoconvert ! "
            f"video/x-raw,format=BGR ! {appsink}"
        ),
        (
            f"rtspsrc location={url} latency=50 drop-on-latency=true protocols=tcp ! "
            "rtph264depay ! h264parse ! nvv4l2decoder enable-max-performance=1 ! "
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
            f"video/x-raw,format=BGR ! {appsink}"
        ),
    ]


def _opencv_has_gstreamer():
    info = cv2.getBuildInformation()
    return any("GStreamer:" in line and "YES" in line for line in info.splitlines())


class _GstAppSinkCapture:
    """Small cv2.VideoCapture-like wrapper around a GStreamer appsink."""

    def __init__(self, pipeline):
        try:
            import gi
        except ModuleNotFoundError:
            system_dist_packages = "/usr/lib/python3/dist-packages"
            if system_dist_packages not in sys.path and Path(system_dist_packages).exists():
                sys.path.append(system_dist_packages)
            import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self._gst = Gst
        self._pipeline = Gst.parse_launch(pipeline)
        self._sink = self._pipeline.get_by_name("sink")
        self._opened = self._sink is not None
        if self._opened:
            self._pipeline.set_state(Gst.State.PLAYING)

    def isOpened(self):
        return self._opened

    def read(self):
        if not self._opened:
            return False, None
        sample = self._sink.emit("try-pull-sample", 1_000_000_000)
        if sample is None:
            return False, None

        buffer = sample.get_buffer()
        caps = sample.get_caps()
        structure = caps.get_structure(0)
        width = structure.get_value("width")
        height = structure.get_value("height")
        ok, info = buffer.map(self._gst.MapFlags.READ)
        if not ok:
            return False, None
        try:
            frame = np.ndarray((height, width, 3), dtype=np.uint8, buffer=info.data).copy()
        finally:
            buffer.unmap(info)
        return True, frame

    def get(self, _prop_id):
        return 0.0

    def set(self, _prop_id, _value):
        return False

    def release(self):
        if self._opened:
            self._pipeline.set_state(self._gst.State.NULL)
            self._opened = False


def _open_gst_appsink_video(source, capture_arg):
    for pipeline in _gstreamer_rtsp_pipelines(
        capture_arg,
        appsink="appsink name=sink emit-signals=false max-buffers=5 drop=true sync=false",
    ):
        capture = _GstAppSinkCapture(pipeline)
        if capture.isOpened():
            return capture
        capture.release()
    raise RuntimeError(f"Failed to open RTSP source with GStreamer appsink: '{source}'")


def _open_gstreamer_video(source, capture_arg):
    """Open supported live sources through an explicit low-latency GStreamer pipeline."""
    if not isinstance(capture_arg, str) or not capture_arg.lower().startswith("rtsp://"):
        return None
    if not _opencv_has_gstreamer():
        return _open_gst_appsink_video(source, capture_arg)

    for pipeline in _gstreamer_rtsp_pipelines(capture_arg):
        capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if capture.isOpened():
            return capture
        capture.release()
    raise RuntimeError(f"Failed to open RTSP source with GStreamer: '{source}'")


def open_video(video_path):
    """Open a file path, camera device, webcam index, or stream URL with OpenCV."""
    source, capture_arg = resolve_video_source(video_path)
    backend = os.environ.get("SEG_TRACKING_VIDEO_BACKEND", "opencv").strip().lower()

    if backend == "gstreamer":
        capture = _open_gstreamer_video(source, capture_arg)
        if capture is not None:
            return source, capture
    elif backend not in {"opencv", "auto"}:
        raise ValueError("SEG_TRACKING_VIDEO_BACKEND must be one of: opencv, gstreamer, auto")
    elif backend == "auto":
        try:
            capture = _open_gstreamer_video(source, capture_arg)
            if capture is not None:
                return source, capture
        except RuntimeError:
            pass

    capture = cv2.VideoCapture(capture_arg)
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: '{source}'")
    # Prefer low-latency behavior for live streams/cameras when the backend supports it.
    if is_live_video_source(source):
        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    return source, capture


def is_live_video_source(source):
    """Return True for webcams and URL-based streams, False for ordinary files."""
    if isinstance(source, int):
        return True
    if not isinstance(source, str):
        return False

    stripped = source.strip().lower()
    if stripped.startswith("webcam:"):
        return True
    if stripped.startswith("/dev/video"):
        return True
    if "://" in stripped:
        return True
    return False


def should_use_latest_frame_reader(video_path):
    """Return True when a source should be consumed as latest-frame live input."""
    if isinstance(video_path, int):
        return True
    if not isinstance(video_path, str):
        return False

    stripped = video_path.strip().lower()
    if stripped == "webcam":
        return True
    if stripped.startswith("/dev/video"):
        return True
    if "://" in stripped:
        return True
    try:
        int(stripped)
        return True
    except ValueError:
        return False


def resized_frame_dimensions(frame_shape, max_dim=None):
    """Return a resized (width, height) that fits within max_dim, preserving aspect ratio."""
    if max_dim is None:
        return None
    max_dim = int(max_dim)
    if max_dim <= 0:
        return None

    height, width = frame_shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_dim:
        return None

    scale = float(max_dim) / float(longest_side)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    return resized_width, resized_height


def resize_frame(frame, max_dim=None):
    """Downscale a frame to fit within max_dim, preserving aspect ratio and avoiding upscaling."""
    target_size = resized_frame_dimensions(frame.shape, max_dim=max_dim)
    if target_size is None:
        return frame
    return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)


def read_first_frame(video_path, max_dim=None):
    """Read one frame from a source without leaving the capture open."""
    if should_use_latest_frame_reader(video_path):
        reader = LatestFrameReader(video_path)
        try:
            ok, frame = reader.read()
        finally:
            reader.release()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read first frame from '{reader.source}'")
        return resize_frame(frame, max_dim=max_dim)

    source, capture = open_video(video_path)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read first frame from '{source}'")
    return resize_frame(frame, max_dim=max_dim)


def read_capture_frame(capture, drop_stale=False, max_grab_frames=8):
    """Read one frame, optionally discarding stale buffered frames first."""
    if not drop_stale:
        return capture.read()

    max_grab_frames = max(1, int(max_grab_frames))
    grabbed_any = False
    for _ in range(max_grab_frames):
        if not capture.grab():
            break
        grabbed_any = True

    if grabbed_any:
        return capture.retrieve()
    return capture.read()


class LatestFrameReader:
    """Continuously drain a live capture and expose only the newest frame."""

    def __init__(self, video_path):
        self.source, self.capture = open_video(video_path)
        self._condition = threading.Condition()
        self._closed = False
        self._latest_frame = None
        self._latest_seq = 0
        self._last_returned_seq = 0
        self._capture_lock = threading.Lock()
        self._thread = threading.Thread(target=self._read_loop, name="latest-frame-reader", daemon=True)
        self._thread.start()

    def _read_loop(self):
        empty_reads = 0
        while True:
            with self._capture_lock:
                if self._closed:
                    return
                ok, frame = self.capture.read()
            with self._condition:
                if self._closed:
                    return
                if ok and frame is not None:
                    empty_reads = 0
                    self._latest_frame = frame
                    self._latest_seq += 1
                    self._condition.notify_all()
                elif not ok:
                    empty_reads += 1
                    if empty_reads >= 30:
                        self._closed = True
                        self._condition.notify_all()
                        return
            if not ok:
                time.sleep(0.03)

    def read(self, timeout=1.0):
        """Return the newest frame, waiting briefly for a frame not yet returned."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while self._latest_seq <= self._last_returned_seq and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=remaining)
            if self._latest_frame is None:
                return False, None
            if self._latest_seq <= self._last_returned_seq and self._closed:
                return False, None
            self._last_returned_seq = self._latest_seq
            return True, self._latest_frame.copy()

    def release(self):
        """Stop the reader and release the underlying capture."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        with self._capture_lock:
            self.capture.release()
        self._thread.join(timeout=1.0)


def create_video_writer(output_path, fps, frame_shape):
    """Create an MP4 writer that matches the current frame size."""
    height, width = frame_shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps and fps > 0 else 30.0,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output video: '{output_path}'")
    return writer
