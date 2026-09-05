import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from jetson_stabilizer.capture import resolve_backend
from jetson_stabilizer.config import (
    CaptureConfig,
    StabilizerConfig,
    apply_overrides,
    config_dict,
    load_config,
)
from jetson_stabilizer.crop import AdaptiveCrop
from jetson_stabilizer.foreground import ForegroundGuardedEstimator
from jetson_stabilizer.geometry import centered_params, matrix_from_centered_params
from jetson_stabilizer.hybrid import (
    HybridGridMotionEstimator,
    LearnedCorrespondences,
)
from jetson_stabilizer.motion import (
    FeatureCorrespondences,
    GridMotionEstimator,
)
from jetson_stabilizer.risk import RiskAwareCorrection
from jetson_stabilizer.trajectory import OneEuroTrajectory

from jetson_stabilizer.benchmarking.benchmark_synthetic import intended_pose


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


class CaptureTests(unittest.TestCase):
    def test_missing_video_path_is_not_misclassified_as_v4l2(self):
        config = CaptureConfig(source="/missing/QuickRotation/0-unstab.mp4")

        self.assertEqual(resolve_backend(config), "file")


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

    def test_foreground_guard_accepts_globally_supported_camera_motion(self):
        frame_size = (640, 360)
        truth = np.array([10.0, -4.0, np.radians(1.5), 0.0])
        transform = matrix_from_centered_params(truth, frame_size)
        current = cv2.warpAffine(
            self.frame,
            transform[:2].astype(np.float32),
            frame_size,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        estimator = ForegroundGuardedEstimator(self.config)
        previous_gray, _ = estimator.prepare(self.frame)
        current_gray, _ = estimator.prepare(current)
        estimate = estimator.estimate(previous_gray, current_gray, frame_size)
        self.assertTrue(estimate.accepted, estimate)
        self.assertEqual(estimate.method, "features")
        self.assertGreaterEqual(estimator.last_support.columns, 3)

    def test_foreground_guard_abstains_from_localized_object_motion(self):
        frame_size = (640, 360)
        previous = np.full((360, 640, 3), 96, dtype=np.uint8)
        current = previous.copy()
        rng = np.random.default_rng(81)
        hand = rng.integers(0, 256, (180, 180, 3), dtype=np.uint8)
        previous[90:270, 190:370] = hand
        current[90:270, 218:398] = hand

        estimator = ForegroundGuardedEstimator(self.config)
        previous_gray, _ = estimator.prepare(previous)
        current_gray, _ = estimator.prepare(current)
        estimate = estimator.estimate(previous_gray, current_gray, frame_size)

        self.assertIn(
            estimate.method,
            {"foreground-ambiguous", "foreground-rejected", "foreground-phase"},
        )
        if estimate.accepted:
            guarded = centered_params(estimate.matrix, frame_size)
            self.assertLess(np.linalg.norm(guarded[:2]), 14.0)
        else:
            np.testing.assert_array_equal(estimate.matrix, np.eye(3))
            self.assertTrue(estimate.scene_cut)
        self.assertLess(estimator.last_support.columns, 3)

    def test_tile_consensus_uses_static_corners_as_background_anchors(self):
        frame_size = (640, 360)
        rng = np.random.default_rng(91)
        previous = rng.integers(0, 256, (180, 320), dtype=np.uint8)
        current = previous.copy()
        moving = rng.integers(0, 256, (100, 180), dtype=np.uint8)
        previous[40:140, 70:250] = moving
        current[40:140, 82:262] = moving
        candidate = matrix_from_centered_params(
            np.array([24.0, 0.0, 0.0, 0.0]),
            frame_size,
        )
        estimator = ForegroundGuardedEstimator(self.config)
        consensus = estimator._tile_consensus(
            previous,
            current,
            candidate,
            frame_size,
        )
        self.assertGreaterEqual(consensus.identity_corners, 2)
        self.assertGreater(consensus.identity_corners, consensus.candidate_corners)

    def test_hybrid_merges_only_spatially_novel_learned_anchors(self):
        config = StabilizerConfig()
        config.hybrid.deduplication_radius = 3.0
        config.hybrid.minimum_matches = 1
        estimator = object.__new__(HybridGridMotionEstimator)
        estimator._learned_source = SimpleNamespace(config=config.hybrid)
        classical = FeatureCorrespondences(
            source=np.array([[10.0, 10.0], [80.0, 80.0]], dtype=np.float32),
            destination=np.array([[12.0, 10.0], [82.0, 80.0]], dtype=np.float32),
            classical_tracks=2,
        )
        learned = LearnedCorrespondences(
            source=np.array([[11.0, 10.0], [150.0, 100.0]], dtype=np.float32),
            destination=np.array([[13.0, 10.0], [152.0, 100.0]], dtype=np.float32),
            extraction_ms=5.0,
            matching_ms=10.0,
            backend="test",
        )

        merged = estimator._merge_correspondences(classical, learned)

        self.assertIsNotNone(merged)
        self.assertEqual(merged.classical_tracks, 2)
        self.assertEqual(merged.learned_tracks, 1)
        np.testing.assert_array_equal(merged.source[-1], [150.0, 100.0])

    def test_hybrid_rejects_nearby_anchor_when_its_motion_disagrees(self):
        config = StabilizerConfig()
        config.hybrid.deduplication_radius = 3.0
        config.hybrid.minimum_matches = 1
        estimator = object.__new__(HybridGridMotionEstimator)
        estimator._learned_source = SimpleNamespace(config=config.hybrid)
        classical = FeatureCorrespondences(
            source=np.array([[10.0, 10.0]], dtype=np.float32),
            destination=np.array([[12.0, 10.0]], dtype=np.float32),
            classical_tracks=1,
        )
        learned = LearnedCorrespondences(
            source=np.array([[11.0, 10.0]], dtype=np.float32),
            destination=np.array([[25.0, 10.0]], dtype=np.float32),
            extraction_ms=5.0,
            matching_ms=10.0,
            backend="test",
        )

        merged = estimator._merge_correspondences(classical, learned)

        self.assertIsNotNone(merged)
        self.assertEqual(merged.classical_tracks, 1)
        self.assertEqual(merged.learned_tracks, 0)

class SmoothingTests(unittest.TestCase):
    def test_risk_candidate_changes_only_risk_enabled(self):
        baseline = config_dict(load_config("configs/jetson_nano.yaml"))
        candidate = config_dict(load_config("configs/jetson_risk_aware.yaml"))
        differences = {
            f"{section}.{key}"
            for section in baseline
            for key in baseline[section]
            if baseline[section][key] != candidate[section][key]
        }
        self.assertEqual(differences, {"risk.enabled"})

    def test_coherent_intent_ablation_changes_only_one_variable(self):
        legacy = config_dict(
            apply_overrides(
                load_config("configs/jetson_risk_aware.yaml"),
                ["smoothing.intent_coherence_enabled=false"],
            )
        )
        coherent = config_dict(
            apply_overrides(
                load_config("configs/jetson_risk_aware.yaml"),
                ["smoothing.intent_coherence_enabled=true"],
            )
        )
        differences = {
            f"{section}.{key}"
            for section in legacy
            for key in legacy[section]
            if legacy[section][key] != coherent[section][key]
        }
        self.assertEqual(
            differences,
            {"smoothing.intent_coherence_enabled"},
        )

    def test_typed_research_overrides_are_validated(self):
        config = apply_overrides(
            StabilizerConfig(),
            [
                "smoothing.min_cutoff_hz=0.75",
                "crop.adaptive=false",
                "crop.min_zoom=1.04",
            ],
        )
        self.assertAlmostEqual(config.smoothing.min_cutoff_hz, 0.75)
        self.assertFalse(config.crop.adaptive)
        self.assertAlmostEqual(config.crop.min_zoom, 1.04)
        with self.assertRaises(ValueError):
            apply_overrides(config, ["crop.min_zoom=1.30"])

    def test_hybrid_overrides_are_typed_and_validated(self):
        config = apply_overrides(
            StabilizerConfig(),
            [
                "hybrid.enabled=true",
                "hybrid.top_k=128",
                "hybrid.maximum_matches=96",
            ],
        )
        self.assertTrue(config.hybrid.enabled)
        self.assertEqual(config.hybrid.top_k, 128)
        with self.assertRaises(ValueError):
            apply_overrides(config, ["hybrid.top_k=0"])

    def test_quick_rotation_profile_has_two_deliberate_turns(self):
        angles = np.degrees(
            [intended_pose(index, "quick-rotation")[2] for index in range(210)]
        )
        self.assertAlmostEqual(float(angles[29]), 0.0)
        self.assertAlmostEqual(float(angles[90]), 30.0)
        self.assertAlmostEqual(float(angles[180]), 0.0)
        self.assertGreater(float(np.max(np.diff(angles))), 0.49)
        self.assertLess(float(np.min(np.diff(angles))), -0.49)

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


class RiskControllerTests(unittest.TestCase):
    def test_disabled_controller_is_bit_exact(self):
        config = StabilizerConfig()
        controller = RiskAwareCorrection(config, (640, 360))
        correction = matrix_from_centered_params(
            np.array([12.0, -4.0, np.radians(2.0), 0.0]), (640, 360)
        )
        output = controller.update(
            correction, np.array([10.0, 2.0, 0.1, 0.0]), 1.0, 0.5
        )
        np.testing.assert_array_equal(output, correction)
        self.assertEqual(controller.retention, 1.0)

    def test_harmful_turn_correction_is_globally_attenuated(self):
        config = StabilizerConfig()
        config.risk.enabled = True
        config.risk.attack_rate = 1.0
        controller = RiskAwareCorrection(config, (640, 360))
        identity = np.eye(3)
        controller.update(identity, np.zeros(4), 1.0, 1.0)
        controller.update(identity, np.array([1.0, 0.0, 0.0, 0.0]), 1.0, 1.0)
        requested = matrix_from_centered_params(
            np.array([24.0, 0.0, np.radians(5.0), np.log(1.08)]), (640, 360)
        )
        output = controller.update(
            requested, np.array([2.0, 0.0, 0.0, 0.0]), 1.0, 0.4
        )
        requested_params = centered_params(requested, (640, 360))
        retained = centered_params(output, (640, 360))
        self.assertTrue(controller.active)
        self.assertLess(controller.retention, 1.0)
        np.testing.assert_allclose(
            retained,
            requested_params * controller.retention,
            atol=1e-9,
        )
        self.assertLessEqual(np.exp(retained[3]), np.exp(requested_params[3]))

    def test_non_turn_correction_is_preserved(self):
        config = StabilizerConfig()
        config.risk.enabled = True
        controller = RiskAwareCorrection(config, (640, 360))
        correction = matrix_from_centered_params(
            np.array([20.0, 0.0, np.radians(3.0), 0.0]), (640, 360)
        )
        for index in range(4):
            output = controller.update(
                correction, np.array([float(index), 0.0, 0.0, 0.0]), 0.0, 0.4
            )
        np.testing.assert_allclose(output, correction, atol=1e-12)
        self.assertFalse(controller.active)

    def test_retention_obeys_attack_and_release_limits(self):
        config = StabilizerConfig()
        config.risk.enabled = True
        controller = RiskAwareCorrection(config, (640, 360))
        correction = matrix_from_centered_params(
            np.array([30.0, 0.0, np.radians(4.0), 0.0]), (640, 360)
        )
        previous = controller.retention
        for index in range(20):
            controller.update(
                correction,
                np.array([float(index), 0.0, 0.04 * index, 0.0]),
                1.0,
                0.3,
            )
            delta = controller.retention - previous
            self.assertGreaterEqual(delta, -config.risk.attack_rate - 1e-12)
            self.assertLessEqual(delta, config.risk.release_rate + 1e-12)
            previous = controller.retention


if __name__ == "__main__":
    unittest.main()
