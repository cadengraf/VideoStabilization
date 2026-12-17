"""Public, application-facing API for JetsonStab.

The classes in this module intentionally expose familiar OpenCV-style building
blocks.  Research and capture details stay behind this boundary so applications
can stabilize frames without depending on the command-line implementation.
"""

from __future__ import annotations

import json
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterator, Mapping, Optional

import cv2
import numpy as np

from .capture import lock_camera_focus, make_reader, open_capture, open_writer
from .config import DEFAULT_PROFILE, ForegroundConfig, StabilizerConfig, apply_overrides, load_config, profile_path
from .causal_global_stabilization.frame_engine import StabilizationResult
from .causal_global_stabilization.pipeline import StabilizationPipeline


def load_profile(profile: str = DEFAULT_PROFILE) -> StabilizerConfig:
    """Load a fresh copy of an installed deployment profile."""
    return load_config(profile_path(profile))


def create_config(
    config: StabilizerConfig | str | Path | None = None,
    *,
    profile: str = DEFAULT_PROFILE,
    overrides: Optional[Mapping[str, object]] = None,
) -> StabilizerConfig:
    """Build an independent, validated configuration for an application.

    ``overrides`` uses dotted keys such as ``{"capture.width": 1280}``.
    The supplied config object is copied, so creating an API object never
    mutates application-owned configuration.
    """
    if config is None:
        result = load_profile(profile)
    elif isinstance(config, StabilizerConfig):
        result = deepcopy(config)
    else:
        result = load_config(config)

    if overrides:
        specifications = [
            f"{key}={json.dumps(value)}" for key, value in overrides.items()
        ]
        apply_overrides(result, specifications)
    return result


class Stabilizer:
    """Stateful causal stabilizer for frames supplied by any application.

    Call :meth:`process` when only the stabilized frame is needed, or
    :meth:`process_result` for motion, crop, risk, and timing telemetry.
    Instances are stateful and should not be shared between video streams.
    """

    def __init__(
        self,
        config: StabilizerConfig | str | Path | None = None,
        *,
        profile: str = DEFAULT_PROFILE,
        overrides: Optional[Mapping[str, object]] = None,
        foreground_guard: Optional[bool] = None,
        foreground_config: Optional[ForegroundConfig] = None,
    ) -> None:
        self.config = create_config(config, profile=profile, overrides=overrides)
        cv2.setNumThreads(self.config.runtime.cv_threads)
        smoothing = self.config.smoothing
        #: Frames of display delay (33 ms each at 30 fps); see process_result.
        self.lookahead = (
            int(smoothing.window_lookahead_frames) if smoothing.mode == "window" else 0
        )
        self.pipeline = StabilizationPipeline(
            self.config,
            foreground_guard=foreground_guard,
            foreground_config=foreground_config,
        )
        self.foreground_guard = self.pipeline.foreground_guard
        self._previous_timestamp: Optional[float] = None
        self.last_result: Optional[StabilizationResult] = None

    def reset(self) -> None:
        """Forget the current camera trajectory and begin a new stream."""
        self.pipeline.reset()
        self._previous_timestamp = None
        self.last_result = None

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy array")
        if frame.dtype != np.uint8:
            raise ValueError("frame must use uint8 pixels")
        if frame.size == 0 or frame.ndim not in (2, 3):
            raise ValueError("frame must be a non-empty grayscale or BGR image")
        if frame.ndim == 3 and frame.shape[2] != 3:
            raise ValueError("color frames must have exactly three BGR channels")

    def process_result(
        self,
        frame: np.ndarray,
        dt: Optional[float] = None,
        *,
        timestamp: Optional[float] = None,
    ) -> Optional[StabilizationResult]:
        """Stabilize one frame and return the frame plus full telemetry.

        With smoothing lookahead (``self.lookahead > 0``) the returned result
        belongs to the frame supplied ``lookahead`` calls earlier: the first
        frame of a stream is returned at once, the next ``lookahead`` calls
        return None while the buffer fills; call :meth:`flush`
        at end of stream for the held frames. Without lookahead every call
        returns the result for the frame just supplied.

        Supply either the elapsed seconds since the prior frame (``dt``) or a
        monotonic source ``timestamp``. When neither is supplied, the configured
        capture frame rate is used.
        """
        self._validate_frame(frame)
        if dt is not None and timestamp is not None:
            raise ValueError("supply dt or timestamp, not both")
        if timestamp is not None:
            timestamp = float(timestamp)
            if not np.isfinite(timestamp):
                raise ValueError("timestamp must be finite")
            dt = (
                None
                if self._previous_timestamp is None
                else timestamp - self._previous_timestamp
            )
            self._previous_timestamp = timestamp
        result = self.pipeline.process(frame, dt)
        if result is not None:
            self.last_result = result
        return result

    def flush(self) -> list[StabilizationResult]:
        """Return the frames still held by the lookahead buffer, in order."""
        results = list(self.pipeline.flush())
        if results:
            self.last_result = results[-1]
        return results

    def process(
        self,
        frame: np.ndarray,
        dt: Optional[float] = None,
        *,
        timestamp: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Stabilize one frame and return only its BGR/grayscale image.

        Returns None while a lookahead buffer fills (see :meth:`process_result`).
        """
        result = self.process_result(frame, dt, timestamp=timestamp)
        return None if result is None else result.frame

    __call__ = process


class StabilizedCapture:
    """OpenCV-style stabilized stream reader for cameras, streams, and files."""

    def __init__(
        self,
        source: int | str | Path | None = None,
        *,
        config: StabilizerConfig | str | Path | None = None,
        profile: str = DEFAULT_PROFILE,
        backend: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[float] = None,
        fourcc: Optional[str] = None,
        threaded: Optional[bool] = None,
        overrides: Optional[Mapping[str, object]] = None,
        foreground_guard: Optional[bool] = None,
        foreground_config: Optional[ForegroundConfig] = None,
    ) -> None:
        effective_overrides = dict(overrides or {})
        if source is not None:
            effective_overrides["capture.source"] = str(source)
        for key, value in {
            "capture.backend": backend,
            "capture.width": width,
            "capture.height": height,
            "capture.fps": fps,
            "capture.fourcc": fourcc,
            "capture.threaded": threaded,
        }.items():
            if value is not None:
                effective_overrides[key] = value

        self.stabilizer = Stabilizer(
            config,
            profile=profile,
            overrides=effective_overrides,
            foreground_guard=foreground_guard,
            foreground_config=foreground_config,
        )
        self.config = self.stabilizer.config
        self.capture, self.backend = open_capture(self.config.capture)
        self.autofocus_locked = bool(
            self.backend != "file"
            and self.config.capture.lock_autofocus
            and lock_camera_focus(self.capture)
        )
        try:
            self._reader = make_reader(
                self.capture,
                self.config.capture,
                self.backend,
            )
        except Exception:
            self.capture.release()
            raise

        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.fps = float(self.config.capture.fps)
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.last_raw_frame: Optional[np.ndarray] = None
        self.last_result: Optional[StabilizationResult] = None
        self.last_timestamp: Optional[float] = None
        self.last_sequence = 0
        self.last_dropped = 0
        self.last_read_ms = 0.0
        self.frame_count = 0
        self._released = False
        # Raw frames and capture data waiting for their delayed result, and
        # flushed results waiting to be returned (smoothing lookahead only).
        self._held: deque = deque()
        self._drained: deque = deque()
        self._exhausted = False

    def is_opened(self) -> bool:
        """Return whether this stream is still available for reading."""
        return not self._released and bool(self.capture.isOpened())

    def isOpened(self) -> bool:  # noqa: N802 - matches cv2.VideoCapture
        """OpenCV-compatible alias for :meth:`is_opened`."""
        return self.is_opened()

    def get(self, property_id: int) -> float:
        """Read a property from the underlying ``cv2.VideoCapture``."""
        return float(self.capture.get(property_id))

    def read_result(self) -> tuple[bool, Optional[StabilizationResult]]:
        """Read and stabilize the next frame, including telemetry."""
        if self._released:
            return False, None
        result = None
        while result is None:
            if self._exhausted:
                if not self._drained:
                    return False, None
                result = self._drained.popleft()
                break
            ok, frame, timestamp, sequence, read_ms = self._reader.read()
            if not ok or frame is None:
                # End of stream: hand back frames held by lookahead, if any.
                self._exhausted = True
                self._drained.extend(self.stabilizer.flush())
                continue
            self._held.append((frame, timestamp, sequence, read_ms))
            if self.backend == "file":
                dt = 1.0 / max(self.fps, 1.0)
                result = self.stabilizer.process_result(frame, dt=dt)
            else:
                result = self.stabilizer.process_result(frame, timestamp=timestamp)
        frame, timestamp, sequence, read_ms = self._held.popleft()
        self.last_raw_frame = frame
        self.last_result = result
        self.last_timestamp = float(timestamp)
        self.last_dropped = max(0, int(sequence) - self.last_sequence - 1)
        self.last_sequence = int(sequence)
        self.last_read_ms = float(read_ms)
        self.frame_count += 1
        return True, result

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read the next frame using the familiar ``(ok, frame)`` contract."""
        ok, result = self.read_result()
        return ok, result.frame if result is not None else None

    def release(self) -> None:
        """Release the source. Calling this more than once is safe."""
        if not self._released:
            self._reader.release()
            self._released = True

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass

    def __enter__(self) -> "StabilizedCapture":
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            ok, frame = self.read()
            if not ok or frame is None:
                return
            yield frame


def open_webcam(
    index: int = 0,
    **kwargs: object,
) -> StabilizedCapture:
    """Open a webcam as a stabilized OpenCV-style capture object."""
    return StabilizedCapture(index, **kwargs)


def preview_webcam(
    index: int = 0,
    *,
    side_by_side: bool = True,
    window: str = "JetsonStab",
    **kwargs: object,
) -> int:
    """Open an interactive stabilized webcam preview until q or Esc is pressed."""
    try:
        with open_webcam(index, **kwargs) as camera:
            print(
                f"Camera {index} via {camera.backend}: "
                f"{camera.width}x{camera.height} @ {camera.fps:.2f} FPS. "
                f"Autofocus {'locked' if camera.autofocus_locked else 'unchanged'}. "
                "Press q or Esc to quit.",
                flush=True,
            )
            while True:
                ok, stable = camera.read()
                if not ok or stable is None:
                    break
                shown = stable.copy()
                if camera.last_result is not None:
                    method = camera.last_result.motion.method
                    color = (
                        (0, 180, 255)
                        if method.startswith("foreground-")
                        else (0, 255, 0)
                    )
                    cv2.putText(
                        shown,
                        f"motion: {method}",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                if side_by_side and camera.last_raw_frame is not None:
                    shown = cv2.hconcat((camera.last_raw_frame, shown))
                cv2.imshow(window, shown)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        cv2.destroyAllWindows()
    return 0


@dataclass(frozen=True)
class VideoSummary:
    """Summary returned by :func:`stabilize_video`."""

    output: Path
    frames: int
    elapsed_seconds: float
    processing_fps: float
    source_fps: float
    risk_activation_fraction: float


def stabilize_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    config: StabilizerConfig | str | Path | None = None,
    profile: str = DEFAULT_PROFILE,
    overwrite: bool = False,
    overrides: Optional[Mapping[str, object]] = None,
    progress: Optional[Callable[[int, StabilizationResult], None]] = None,
    foreground_guard: Optional[bool] = None,
    foreground_config: Optional[ForegroundConfig] = None,
) -> VideoSummary:
    """Stabilize a video file and return a compact processing summary."""
    source = Path(input_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input video does not exist: {source}")
    if source == output:
        raise ValueError("input_path and output_path must be different")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}")

    capture_overrides = dict(overrides or {})
    capture_overrides.update(
        {
            "capture.backend": "file",
            "capture.threaded": False,
            "runtime.preview": False,
            "runtime.output": "",
        }
    )
    start = perf_counter()
    frames = 0
    risk_active = 0
    with StabilizedCapture(
        source,
        config=config,
        profile=profile,
        overrides=capture_overrides,
        foreground_guard=foreground_guard,
        foreground_config=foreground_config,
    ) as stream:
        writer = None
        try:
            while True:
                ok, result = stream.read_result()
                if not ok or result is None:
                    break
                if writer is None:
                    height, width = result.frame.shape[:2]
                    runtime = deepcopy(stream.config.runtime)
                    writer, _ = open_writer(
                        str(output), runtime, width, height, stream.fps
                    )
                writer.write(result.frame)
                frames += 1
                risk_active += int(result.risk_active)
                if progress is not None:
                    progress(frames, result)
        finally:
            if writer is not None:
                writer.release()

    if frames == 0:
        raise RuntimeError(f"Input video returned no frames: {source}")
    elapsed = max(perf_counter() - start, 1e-9)
    return VideoSummary(
        output=output,
        frames=frames,
        elapsed_seconds=elapsed,
        processing_fps=frames / elapsed,
        source_fps=stream.fps,
        risk_activation_fraction=risk_active / frames,
    )
