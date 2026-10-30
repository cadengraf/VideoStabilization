import cv2
import numpy as np
import pytest

from jetson_stabilizer.config import load_config
from jetson_stabilizer.causal_global_stabilization.crop_constraint import AdaptiveCrop
from jetson_stabilizer.causal_global_stabilization.causal_path import OneEuroTrajectory
from jetson_stabilizer.causal_global_stabilization.feature_motion import GridMotionEstimator
from jetson_stabilizer.causal_global_stabilization.frame_engine import CausalGlobalStabilizer
from jetson_stabilizer.causal_global_stabilization.transform_geometry import matrix_from_centered_params


def test_persistent_tracks_reuse_only_when_supported():
    config = load_config("jetson_stabilizer/profiles/jetson.yaml")
    config.motion.persist_features = True
    config.motion.motion_prior_lk = True
    estimator = GridMotionEstimator(config)
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (144, 256), dtype=np.uint8)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 2], [0, 1, 0]]), (256, 144))
    shifted_again = cv2.warpAffine(frame, np.float32([[1, 0, 4], [0, 1, 0]]), (256, 144))
    first = estimator.estimate(frame, shifted, (1280, 720))
    second = estimator.estimate(shifted, shifted_again, (1280, 720))
    assert first.accepted and second.accepted
    assert first.feature_detection_ms > 0
    assert second.feature_detection_ms == 0
    estimator.reset()
    third = estimator.estimate(frame, shifted, (1280, 720))
    assert third.accepted and third.feature_detection_ms > 0


def test_cached_crop_fraction_remains_feasible_and_near_full_search():
    config = load_config("jetson_stabilizer/profiles/jetson.yaml")
    config.crop.cache_fraction = True
    crop = AdaptiveCrop(config, (1280, 720))
    zoom = config.crop.max_zoom
    for x in np.r_[np.linspace(100, 230, 20), np.linspace(230, 100, 20)]:
        params = np.array([x, 4.0, np.radians(0.5), 0.0])
        fraction = crop._maximum_scalar_fraction(params, zoom)
        crop.correction_fraction = fraction
        candidate = matrix_from_centered_params(params * fraction, crop.frame_size)
        assert crop._is_feasible(crop._zoom_matrix(zoom) @ candidate)
        low, high = 0.0, 1.0
        for _ in range(14):
            middle = (low + high) / 2
            trial = matrix_from_centered_params(params * middle, crop.frame_size)
            if crop._is_feasible(crop._zoom_matrix(zoom) @ trial):
                low = middle
            else:
                high = middle
        assert abs(fraction - low) <= 2 / 16384


def test_rotation_filter_controls_do_not_change_translation_pose():
    default = load_config("jetson_stabilizer/profiles/jetson.yaml")
    changed = load_config("jetson_stabilizer/profiles/jetson.yaml")
    changed.smoothing.rotation_min_cutoff_hz = 0.25
    changed.smoothing.rotation_responsiveness = 0.25
    original_filter = OneEuroTrajectory(default, (1280, 720))
    rotation_filter = OneEuroTrajectory(changed, (1280, 720))
    step = matrix_from_centered_params(
        np.array([3.0, 1.0, np.radians(2.0), 0.0]), (1280, 720)
    )
    for _ in range(6):
        _, _, original = original_filter.update(step, 1 / 30, 0.9)
        _, _, modified = rotation_filter.update(step, 1 / 30, 0.9)
    np.testing.assert_allclose(original[:2], modified[:2], atol=1e-10)
    assert not np.isclose(original[2], modified[2])


def test_explicit_cuda_warp_rejects_missing_backend():
    if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
        pytest.skip("CUDA is available on this host")
    config = load_config("jetson_stabilizer/profiles/jetson.yaml")
    config.runtime.warp_backend = "cuda"
    with pytest.raises(RuntimeError, match="CUDA warp requested"):
        CausalGlobalStabilizer(config)
