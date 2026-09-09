import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from jetson_stabilizer import (
    StabilizedCapture,
    Stabilizer,
    create_config,
    load_profile,
    stabilize_video,
)
from jetson_stabilizer.config import StabilizerConfig, config_dict, load_config
from jetson_stabilizer.foreground import ForegroundGuardedEstimator
from jetson_stabilizer.motion import GridMotionEstimator


ROOT = Path(__file__).resolve().parents[1]


class FrameApiTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.frame = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)

    def test_installed_profile_matches_selected_deployment(self):
        self.assertEqual(
            config_dict(load_profile()),
            config_dict(load_config(ROOT / "configs" / "jetson_risk_aware.yaml")),
        )

    def test_deployment_defaults_keep_legacy_controller(self):
        installed = config_dict(load_profile())
        application = config_dict(load_config(ROOT / "config.yaml"))
        for section in ("motion", "smoothing", "crop", "risk", "hybrid", "foreground"):
            self.assertEqual(application[section], installed[section], section)
        self.assertFalse(installed["smoothing"]["intent_coherence_enabled"])
        self.assertFalse(installed["hybrid"]["enabled"])
        self.assertTrue(installed["risk"]["enabled"])

    def test_config_is_copied_and_accepts_dotted_overrides(self):
        original = StabilizerConfig()
        configured = create_config(
            original,
            overrides={"capture.width": 960, "risk.enabled": True},
        )
        self.assertEqual(configured.capture.width, 960)
        self.assertTrue(configured.risk.enabled)
        self.assertEqual(original.capture.width, 1280)
        self.assertFalse(original.risk.enabled)

    def test_frame_and_telemetry_interfaces_share_state(self):
        stabilizer = Stabilizer()
        self.assertIsInstance(
            stabilizer.pipeline.components.motion_estimator,
            ForegroundGuardedEstimator,
        )
        stable = stabilizer.process(self.frame, timestamp=10.0)
        self.assertEqual(stable.shape, self.frame.shape)
        components = stabilizer.pipeline.components
        self.assertIsNotNone(components.trajectory_filter)
        self.assertIsNotNone(components.crop_projector)
        self.assertIsNotNone(components.correction_guard)
        shifted = np.roll(self.frame, 2, axis=1)
        result = stabilizer.process_result(shifted, timestamp=10.0 + 1.0 / 30.0)
        self.assertIs(stabilizer.last_result, result)
        self.assertEqual(result.frame.shape, self.frame.shape)
        self.assertEqual(result.warp.shape, (3, 3))
        stabilizer.reset()
        self.assertIsNone(stabilizer.last_result)

    def test_foreground_guard_can_be_disabled_for_paper_reproduction(self):
        stabilizer = Stabilizer(foreground_guard=False)
        estimator = stabilizer.pipeline.components.motion_estimator
        self.assertIsInstance(estimator, GridMotionEstimator)
        self.assertNotIsInstance(
            estimator,
            ForegroundGuardedEstimator,
        )

    def test_invalid_frame_and_ambiguous_timing_are_rejected(self):
        stabilizer = Stabilizer()
        with self.assertRaises(ValueError):
            stabilizer.process(self.frame.astype(np.float32))
        with self.assertRaises(ValueError):
            stabilizer.process(np.zeros((10, 10, 4), dtype=np.uint8))
        with self.assertRaises(ValueError):
            stabilizer.process(self.frame, dt=1.0 / 30.0, timestamp=1.0)


class _FakeCapture:
    def __init__(self):
        self.released = False

    def get(self, property_id):
        return {
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_WIDTH: 320.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 180.0,
        }.get(property_id, 0.0)

    def isOpened(self):
        return not self.released

    def release(self):
        self.released = True


class _FakeReader:
    def __init__(self, capture, frame):
        self.capture = capture
        self.frames = [(True, frame, 4.0, 1, 0.25)]

    def read(self):
        if self.frames:
            return self.frames.pop(0)
        return False, None, 4.1, 1, 0.0

    def release(self):
        self.capture.release()


class _FakeWriter:
    def __init__(self):
        self.frames = []
        self.released = False

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True


class CaptureApiTests(unittest.TestCase):
    def test_capture_uses_opencv_read_contract_and_releases(self):
        frame = np.full((180, 320, 3), 80, dtype=np.uint8)
        capture = _FakeCapture()
        reader = _FakeReader(capture, frame)
        with (
            patch(
                "jetson_stabilizer.api.open_capture",
                return_value=(capture, "v4l2"),
            ),
            patch("jetson_stabilizer.api.make_reader", return_value=reader),
        ):
            with StabilizedCapture(2, width=320, height=180) as camera:
                self.assertTrue(camera.isOpened())
                ok, stable = camera.read()
                self.assertTrue(ok)
                self.assertEqual(stable.shape, frame.shape)
                self.assertEqual(camera.config.capture.source, "2")
                self.assertEqual(camera.frame_count, 1)
                self.assertIsNotNone(camera.last_result)
                ok, stable = camera.read()
                self.assertFalse(ok)
                self.assertIsNone(stable)
            self.assertTrue(capture.released)
            self.assertFalse(camera.is_opened())

    def test_missing_video_is_reported_before_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.mp4"
            with self.assertRaises(FileNotFoundError):
                stabilize_video(missing, Path(directory) / "stable.mp4")

    def test_video_helper_uses_the_same_capture_and_frame_api(self):
        frame = np.full((180, 320, 3), 100, dtype=np.uint8)
        capture = _FakeCapture()
        reader = _FakeReader(capture, frame)
        writer = _FakeWriter()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            source.touch()
            output = Path(directory) / "stable.mp4"
            with (
                patch(
                    "jetson_stabilizer.api.open_capture",
                    return_value=(capture, "file"),
                ),
                patch("jetson_stabilizer.api.make_reader", return_value=reader),
                patch(
                    "jetson_stabilizer.api.open_writer",
                    return_value=(writer, "test"),
                ),
            ):
                summary = stabilize_video(source, output)
        self.assertEqual(summary.frames, 1)
        self.assertEqual(summary.source_fps, 30.0)
        self.assertEqual(len(writer.frames), 1)
        self.assertTrue(writer.released)
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
