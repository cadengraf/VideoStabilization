import cv2
import numpy as np

from jetson_stabilizer.causal_global_stabilization.quality_fill import TemporalBorderFiller
from jetson_stabilizer.causal_global_stabilization.quality_filter import WindowIntent
from jetson_stabilizer.causal_global_stabilization.quality_motion import fit_balanced_similarity
from jetson_stabilizer.causal_global_stabilization.transform_geometry import IDENTITY_3


def test_balanced_fit_prefers_spread_background_over_one_dense_foreground():
    rng = np.random.default_rng(4)
    background = rng.uniform([4, 4], [252, 140], size=(120, 2))
    foreground = rng.uniform([105, 50], [145, 88], size=(150, 2))
    source = np.vstack((background, foreground)).astype(np.float32)
    destination = np.vstack((background + [4, 2], foreground + [-12, 1])).astype(np.float32)
    result = fit_balanced_similarity(
        source, destination, (144, 256), rows=3, columns=4,
        threshold=1.5, iterations=300, seed=4,
    )
    assert result is not None
    np.testing.assert_allclose(result.matrix[:, 2], [4, 2], atol=0.5)


def test_window_intent_rejects_sign_flips():
    sustained = WindowIntent(5)
    jitter = WindowIntent(5)
    for index in range(5):
        steady_score = sustained.update(np.array([1.0, 0.0, 0.0, 0.0]))
        jitter_score = jitter.update(np.array([(-1.0) ** index, 0.0, 0.0, 0.0]))
    assert steady_score[0] > 0.9
    assert jitter_score[0] < 0.2


def test_temporal_fill_uses_previous_source_pixels_for_exposed_border():
    filler = TemporalBorderFiller()
    previous = np.full((40, 60, 3), (0, 0, 255), dtype=np.uint8)
    filler.fill(previous, (40, 60), IDENTITY_3, IDENTITY_3)
    current = np.full((40, 60, 3), (0, 255, 0), dtype=np.uint8)
    correction = np.array([[1, 0, 8], [0, 1, 0]], dtype=np.float64)
    step = np.array([[1, 0, -8], [0, 1, 0]], dtype=np.float64)
    rendered = cv2.warpAffine(current, correction.astype(np.float32), (60, 40),
                              borderMode=cv2.BORDER_CONSTANT)
    filled, ratio = filler.fill(rendered, (40, 60), correction, step)
    assert ratio > 0.1
    np.testing.assert_array_equal(filled[:, :8], previous[:, :8])
