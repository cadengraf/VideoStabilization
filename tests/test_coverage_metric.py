import unittest

import numpy as np

from jetson_stabilizer.benchmarking.paper.paper_metrics import geometric_coverage


class CoverageMetricTests(unittest.TestCase):
    """Regression: cv2.intersectConvexConvex gave ~0.25-0.8 for near-identity homographies."""

    def test_near_identity_is_full_coverage(self):
        homography = np.array([[1, -1.43e-14, -6.46e-13], [1.83e-15, 1, -4.29e-13], [1.96e-17, -2.34e-17, 1]])
        valid, retained = geometric_coverage(homography, (640, 360), (640, 360))
        self.assertAlmostEqual(valid, 1.0, places=9)
        self.assertAlmostEqual(retained, 1.0, places=9)

    def test_shift_and_zoom(self):
        shift = np.array([[1, 0, 64], [0, 1, 0], [0, 0, 1.0]])
        self.assertEqual(tuple(round(v, 6) for v in geometric_coverage(shift, (640, 360), (640, 360))), (0.9, 0.9))
        zoom = np.array([[1.08, 0, -0.04 * 640], [0, 1.08, -0.04 * 360], [0, 0, 1.0]])
        valid, retained = geometric_coverage(zoom, (640, 360), (640, 360))
        self.assertAlmostEqual(valid, 1.0, places=9)
        self.assertAlmostEqual(retained, 1 / 1.08 ** 2, places=6)


if __name__ == "__main__":
    unittest.main()
