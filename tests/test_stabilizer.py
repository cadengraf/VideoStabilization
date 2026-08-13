import unittest

import cv2
import numpy as np

from jetson_stabilizer.config import StabilizerConfig
from jetson_stabilizer.core import (
    AdaptiveCrop,
    GridMotionEstimator,
    OneEuroTrajectory,
    centered_params,
    matrix_from_centered_params,
)


class GeometryTests(unittest.TestCase):
    def test_centered_similarity_round_trip(self):
        frame_size = (1280, 720)
        expected = np.array([17.5, -8.25, np.radians(4.0), np.log(1.025)])
        matrix = matrix_from_centered_params(expected, frame_size)
        actual = centered_params(matrix, frame_size)
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_composed_path_correction_is_exact(self):
        frame_size = (640, 480)
        first = matrix_from_centered_params(
            np.array([8.0, 2.0, np.radians(3.0), 0.0]),
            frame_size,
        )
        second = matrix_from_centered_params(
            np.array([-3.0, 5.0, np.radians(-1.0), 0.0]),
            frame_size,
        )
        path = second @ first
        correction = np.linalg.inv(path)
        np.testing.assert_allclose(correction @ path, np.eye(3), atol=1e-9)


class MotionEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.config = StabilizerConfig()
        self.config.motion.estimate_width = 320
        self.config.motion.estimate_height = 180
        rng = np.random.default_rng(12)
        texture = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
        self.frame = cv2.GaussianBlur(texture, (3, 3), 0)

    def test_recovers_translation_and_rotation(self):
        frame_size = (640, 360)
        truth = np.array([13.0, -7.0, np.radians(3.0), 0.0])
        transform = matrix_from_centered_params(truth, frame_size)
        current = cv2.warpAffine(
            self.frame,
            transform[:2].astype(np.float32),
            frame_size,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        estimator = GridMotionEstimator(self.config)
        previous_gray, _ = estimator.prepare(self.frame)
        current_gray, _ = estimator.prepare(current)
        estimate = estimator.estimate(previous_gray, current_gray, frame_size)
        self.assertTrue(estimate.accepted, estimate)
        predicted = centered_params(estimate.matrix, frame_size)
        np.testing.assert_allclose(predicted[:2], truth[:2], atol=0.8)
        self.assertAlmostEqual(predicted[2], truth[2], delta=np.radians(0.25))
        self.assertGreaterEqual(estimate.coverage, self.config.motion.min_coverage)

    def test_rejects_scene_cut(self):
        estimator = GridMotionEstimator(self.config)
        first = np.zeros((180, 320), dtype=np.uint8)
        second = np.full((180, 320), 255, dtype=np.uint8)
        estimate = estimator.estimate(first, second, (640, 360))
        self.assertTrue(estimate.scene_cut)
        self.assertFalse(estimate.accepted)

    def test_phase_fallback_recovers_translation(self):
        self.config.motion.min_tracks = 10_000
        self.config.motion.phase_min_response = 0.05
        frame_size = (640, 360)
        truth = np.array([9.0, -5.0, 0.0, 0.0])
        transform = matrix_from_centered_params(truth, frame_size)
        current = cv2.warpAffine(
            self.frame,
            transform[:2].astype(np.float32),
            frame_size,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        estimator = GridMotionEstimator(self.config)
        previous_gray, _ = estimator.prepare(self.frame)
        current_gray, _ = estimator.prepare(current)
        estimate = estimator.estimate(previous_gray, current_gray, frame_size)
        self.assertTrue(estimate.accepted, estimate)
        self.assertEqual(estimate.method, "phase")
        predicted = centered_params(estimate.matrix, frame_size)
        np.testing.assert_allclose(predicted[:2], truth[:2], atol=0.8)


class SmoothingTests(unittest.TestCase):
    def test_reduces_high_frequency_camera_path(self):
        config = StabilizerConfig()
        frame_size = (640, 360)
        smoother = OneEuroTrajectory(config, frame_size)
        raw = []
        filtered = []
        previous_path = np.eye(3)
        for index in range(90):
            jitter = 4.0 if index % 2 == 0 else -4.0
            pose = np.array([index * 0.25 + jitter, 0.0, 0.0, 0.0])
            path = matrix_from_centered_params(pose, frame_size)
            step = path @ np.linalg.inv(previous_path)
            _, raw_pose, smooth_pose = smoother.update(step, 1.0 / 30.0, 0.9)
            raw.append(raw_pose[0])
            filtered.append(smooth_pose[0])
            previous_path = path

        raw_acceleration = np.diff(np.asarray(raw), n=2)
        filtered_acceleration = np.diff(np.asarray(filtered), n=2)
        raw_rms = float(np.sqrt(np.mean(raw_acceleration**2)))
        filtered_rms = float(np.sqrt(np.mean(filtered_acceleration**2)))
        self.assertLess(filtered_rms, raw_rms * 0.20)

    def test_rotation_intent_follows_sustained_turn_without_chasing_shake(self):
        config = StabilizerConfig()
        frame_size = (640, 360)

        def run(poses):
            smoother = OneEuroTrajectory(config, frame_size)
            previous = np.eye(3)
            raw = []
            filtered = []
            intent = []
            for pose in poses:
                path = matrix_from_centered_params(pose, frame_size)
                step = path @ np.linalg.inv(previous)
                _, raw_pose, smooth_pose = smoother.update(step, 1.0 / 30.0, 0.9)
                raw.append(raw_pose)
                filtered.append(smooth_pose)
                intent.append(smoother.rotation_intent)
                previous = path
            return np.asarray(raw), np.asarray(filtered), np.asarray(intent)

        turn = [
            np.array([0.0, 0.0, np.radians(0.4 * index), 0.0])
            for index in range(90)
        ]
        raw, filtered, intent = run(turn)
        lag_degrees = abs(np.degrees(raw[-1, 2] - filtered[-1, 2]))
        self.assertGreater(intent[-1], 0.95)
        self.assertLess(lag_degrees, 0.5)

        shake = [
            np.array([0.0, 0.0, np.radians(0.35 if index % 2 else -0.35), 0.0])
            for index in range(90)
        ]
        _, _, intent = run(shake)
        self.assertLess(float(np.max(intent)), 0.10)


class CropTests(unittest.TestCase):
    def test_crop_constrains_correction_to_valid_region(self):
        config = StabilizerConfig()
        config.crop.min_zoom = 1.02
        config.crop.max_zoom = 1.12
        crop = AdaptiveCrop(config, (640, 360))
        excessive = matrix_from_centered_params(
            np.array([150.0, -90.0, np.radians(12.0), 0.0]),
            (640, 360),
        )
        _, zoom, constrained, valid_ratio = crop.update(excessive)
        self.assertLessEqual(zoom, config.crop.max_zoom)
        self.assertGreater(valid_ratio, 0.999)
        constrained_params = centered_params(constrained, (640, 360))
        self.assertLess(np.linalg.norm(constrained_params[:2]), np.hypot(150.0, 90.0))

    def test_fixed_crop_uses_fixed_zoom_as_correction_budget(self):
        config = StabilizerConfig()
        config.crop.adaptive = False
        config.crop.min_zoom = 1.04
        config.crop.max_zoom = 1.30
        crop = AdaptiveCrop(config, (640, 360))
        correction = matrix_from_centered_params(
            np.array([55.0, 0.0, 0.0, 0.0]),
            (640, 360),
        )
        _, zoom, constrained, valid_ratio = crop.update(correction)
        self.assertAlmostEqual(zoom, 1.04)
        self.assertGreater(valid_ratio, 0.999)
        self.assertLess(centered_params(constrained, (640, 360))[0], 20.0)

    def test_ablation_can_disable_crop_constraint(self):
        config = StabilizerConfig()
        config.crop.adaptive = False
        config.crop.min_zoom = 1.02
        config.crop.constrain_correction = False
        crop = AdaptiveCrop(config, (640, 360))
        correction = matrix_from_centered_params(
            np.array([80.0, 0.0, 0.0, 0.0]), (640, 360)
        )
        _, _, applied, valid_ratio = crop.update(correction)
        self.assertAlmostEqual(centered_params(applied, (640, 360))[0], 80.0)
        self.assertLess(valid_ratio, 1.0)

    def test_crop_projection_restores_full_correction_when_feasible(self):
        config = StabilizerConfig()
        config.crop.adaptive = False
        config.crop.min_zoom = 1.04
        crop = AdaptiveCrop(config, (640, 360))
        excessive = matrix_from_centered_params(
            np.array([90.0, 0.0, 0.0, 0.0]), (640, 360)
        )
        crop.update(excessive)
        saturated_fraction = crop.correction_fraction
        self.assertLess(saturated_fraction, 0.5)

        moderate = matrix_from_centered_params(
            np.array([5.0, 0.0, 0.0, 0.0]), (640, 360)
        )
        _, _, _, valid_ratio = crop.update(moderate)
        self.assertAlmostEqual(crop.correction_fraction, 1.0)
        self.assertAlmostEqual(valid_ratio, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
