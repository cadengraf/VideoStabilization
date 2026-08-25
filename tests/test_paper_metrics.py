import unittest

import cv2
import numpy as np

from jetson_stabilizer.benchmarking.paper_metrics import (
    EvaluatorConfig,
    IndependentHomographyEstimator,
    fov_and_distortion,
    geometric_coverage,
    high_frequency_path_components,
    stability_score,
)


class PaperMetricGeometryTests(unittest.TestCase):
    def test_frequency_components_separate_translation_and_rotation(self):
        samples = np.arange(120, dtype=np.float64)
        translation = np.column_stack(
            [np.sin(samples), np.zeros_like(samples), np.zeros_like(samples)]
        )
        translation_rms, rotation_rms = high_frequency_path_components(
            translation, 30.0
        )
        self.assertGreater(translation_rms, 0.1)
        self.assertAlmostEqual(rotation_rms, 0.0)

        rotation = np.column_stack(
            [np.zeros_like(samples), np.zeros_like(samples), np.sin(samples)]
        )
        translation_rms, rotation_rms = high_frequency_path_components(rotation, 30.0)
        self.assertAlmostEqual(translation_rms, 0.0)
        self.assertGreater(rotation_rms, 0.01)

    def test_similarity_fov_and_distortion(self):
        angle = np.radians(7.0)
        zoom = 1.10
        cosine = zoom * np.cos(angle)
        sine = zoom * np.sin(angle)
        homography = np.array(
            [[cosine, -sine, 8.0], [sine, cosine, -3.0], [0.0, 0.0, 1.0]]
        )
        fov, distortion = fov_and_distortion(homography)
        self.assertAlmostEqual(fov, 1.0 / zoom, places=7)
        self.assertAlmostEqual(distortion, 1.0, places=7)

    def test_anisotropy_reduces_distortion_score(self):
        homography = np.diag([1.2, 0.8, 1.0])
        _, distortion = fov_and_distortion(homography)
        self.assertAlmostEqual(distortion, 2.0 / 3.0, places=7)

    def test_geometric_coverage_penalizes_exposed_border(self):
        centered_zoom = np.array(
            [[1.1, 0.0, -32.0], [0.0, 1.1, -18.0], [0.0, 0.0, 1.0]]
        )
        valid, retained = geometric_coverage(centered_zoom, (640, 360), (640, 360))
        self.assertAlmostEqual(valid, 1.0, places=6)
        self.assertAlmostEqual(retained, 1.0 / 1.1**2, places=5)
        translated = np.array(
            [[1.0, 0.0, 80.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        valid, retained = geometric_coverage(translated, (640, 360), (640, 360))
        self.assertAlmostEqual(valid, 0.875, places=6)
        self.assertAlmostEqual(retained, 0.875, places=6)

    def test_frequency_stability_prefers_smooth_path(self):
        frames = 180
        time = np.arange(frames, dtype=np.float64)
        smooth = np.column_stack(
            [0.002 * time, 0.001 * np.sin(2 * np.pi * time / frames), 0.0002 * time]
        )
        jitter = smooth.copy()
        jitter[:, 0] += 0.01 * np.where((time.astype(int) % 2) == 0, 1.0, -1.0)
        jitter[:, 2] += 0.008 * np.sin(2 * np.pi * time / 3.0)
        self.assertGreater(stability_score(smooth), stability_score(jitter))


class IndependentRegistrationTests(unittest.TestCase):
    def test_orb_homography_recovers_known_warp(self):
        rng = np.random.default_rng(44)
        source = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
        source = cv2.GaussianBlur(source, (3, 3), 0)
        truth = cv2.getRotationMatrix2D((320, 180), 3.0, 1.04)
        truth[:, 2] += np.array([7.0, -5.0])
        destination = cv2.warpAffine(
            source, truth, (640, 360), borderMode=cv2.BORDER_REFLECT_101
        )
        config = EvaluatorConfig(estimate_width=640)
        result = IndependentHomographyEstimator(config).estimate(source, destination)
        self.assertIsNotNone(result)
        source_points = np.float32([[80, 80], [560, 80], [560, 280], [80, 280]])
        expected = cv2.transform(source_points.reshape(1, -1, 2), truth).reshape(-1, 2)
        actual = cv2.perspectiveTransform(
            source_points.reshape(1, -1, 2), result.homography
        ).reshape(-1, 2)
        self.assertLess(float(np.mean(np.linalg.norm(actual - expected, axis=1))), 1.0)


if __name__ == "__main__":
    unittest.main()
