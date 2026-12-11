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


def test_bottom_ignore_fraction_masks_feature_detection_band():
    import numpy as np
    from jetson_stabilizer.causal_global_stabilization.feature_motion import GridMotionEstimator
    from jetson_stabilizer.causal_global_stabilization.foreground_guard import ForegroundGuardedEstimator
    from jetson_stabilizer.config import StabilizerConfig, apply_overrides

    config = StabilizerConfig()
    gray = (np.random.default_rng(0).random((180, 320)) * 255).astype(np.uint8)
    assert GridMotionEstimator(config)._feature_mask(gray) is None
    apply_overrides(config, ["motion.bottom_ignore_fraction=0.25"])
    for estimator in (GridMotionEstimator(config), ForegroundGuardedEstimator(config)):
        points = estimator._distributed_features(gray)
        assert points is not None and points[:, 0, 1].max() < 180 - 45
    with pytest.raises(ValueError, match="bottom_ignore_fraction"):
        apply_overrides(config, ["motion.bottom_ignore_fraction=0.6"])


@pytest.mark.parametrize("mode", ["reset", "hold", "predict"])
def test_guard_rejection_mode_controls_path_step(mode):
    from jetson_stabilizer.causal_global_stabilization.feature_motion import MotionEstimate
    from jetson_stabilizer.causal_global_stabilization.foreground_guard import ForegroundGuardedEstimator
    from jetson_stabilizer.config import StabilizerConfig, apply_overrides

    config = StabilizerConfig()
    apply_overrides(config, [f"foreground.rejection_mode={mode}"])
    source = MotionEstimate.identity("features")
    rejected = ForegroundGuardedEstimator(config)._reject_foreground(source, "foreground-rejected", 0.0)
    assert rejected.scene_cut == (mode == "reset") and not rejected.accepted
    if mode == "reset":
        return
    engine = CausalGlobalStabilizer(config)
    engine.frame_size = (320, 180)
    engine.predicted_step[:] = [2.0, 0.0, 0.0, 0.0]
    step, reset = engine._select_path_step(rejected)
    assert not reset
    if mode == "hold":
        assert np.allclose(step, np.eye(3)) and engine.failures == 0
    else:
        decay = config.smoothing.prediction_decay
        assert engine.failures == 1 and np.isclose(step[0, 2], 2.0 * decay)


def test_guard_rejection_mode_is_validated():
    from jetson_stabilizer.config import StabilizerConfig, apply_overrides

    with pytest.raises(ValueError, match="rejection_mode"):
        apply_overrides(StabilizerConfig(), ["foreground.rejection_mode=skip"])


def test_fitted_matrix_keeps_scale_that_correction_drops():
    from jetson_stabilizer.causal_global_stabilization.transform_geometry import centered_params
    from jetson_stabilizer.config import StabilizerConfig, apply_overrides

    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur((rng.random((360, 640)) * 255).astype(np.uint8), (0, 0), 2.0)
    zoom = cv2.warpAffine(base, cv2.getRotationMatrix2D((320, 180), 0.0, 1.03), (640, 360))
    config = StabilizerConfig()
    assert not config.motion.estimate_scale and config.foreground.consensus_model == "applied"
    estimator = GridMotionEstimator(config)
    previous, _ = estimator.prepare(cv2.cvtColor(base, cv2.COLOR_GRAY2BGR))
    current, _ = estimator.prepare(cv2.cvtColor(zoom, cv2.COLOR_GRAY2BGR))
    estimate = estimator.estimate(previous, current, (640, 360))
    assert estimate.accepted and estimate.fitted_matrix is not None
    assert abs(centered_params(estimate.matrix, (640, 360))[3]) < 1e-9
    assert np.isclose(centered_params(estimate.fitted_matrix, (640, 360))[3], np.log(1.03), atol=0.005)
    with pytest.raises(ValueError, match="consensus_model"):
        apply_overrides(config, ["foreground.consensus_model=both"])


def _shaky_frames(count=24, size=(320, 180), seed=5):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur((rng.random((size[1] * 2, size[0] * 2)) * 255).astype(np.uint8), (0, 0), 2.0)
    frames = []
    for i in range(count):
        dx, dy = 3.0 * np.sin(i * 1.7), 2.0 * np.cos(i * 2.3)
        shift = np.float32([[1, 0, -size[0] / 2 + dx], [0, 1, -size[1] / 2 + dy]])
        frames.append(cv2.cvtColor(cv2.warpAffine(base, shift, size), cv2.COLOR_GRAY2BGR))
    return frames


@pytest.mark.parametrize("lookahead", [0, 2])
def test_window_lookahead_delays_then_flushes_every_frame_in_order(lookahead):
    from jetson_stabilizer.config import StabilizerConfig
    from jetson_stabilizer.causal_global_stabilization.pipeline import StabilizationPipeline

    config = StabilizerConfig()
    config.smoothing.mode = "window"
    config.smoothing.window_lookahead_frames = lookahead
    pipeline = StabilizationPipeline(config, foreground_guard=False)
    frames = _shaky_frames()
    returned = [pipeline.process(frame, 1 / 30) for frame in frames]
    # Frame 0 is emitted at once; frames 1..lookahead wait for the buffer.
    assert [r is None for r in returned[: lookahead + 1]] == [False] + [True] * lookahead
    assert all(r is not None for r in returned[lookahead + 1:])
    tail = pipeline.flush()
    assert len(tail) == lookahead
    assert len([r for r in returned if r is not None]) + len(tail) == len(frames)
    assert pipeline.flush() == []


def test_window_mode_smooths_shake_and_lookahead_uses_future_poses():
    from jetson_stabilizer.config import StabilizerConfig

    config = StabilizerConfig()
    config.smoothing.mode = "window"
    trajectory = OneEuroTrajectory(config, (320, 180))
    segment = [np.array([x, 0.0, 0.0, 0.0]) for x in (0.0, 4.0, -4.0, 4.0, -4.0)]
    causal, causal_smooth = trajectory.window_correction(segment, 2, 1 / 30)
    config.smoothing.window_lookahead_frames = 2
    ahead, ahead_smooth = trajectory.window_correction(segment, 2, 1 / 30)
    # Causal window averages frames 0..2; lookahead also sees frames 3 and 4.
    assert np.isclose(causal_smooth[0], np.average([0.0, 4.0, -4.0], weights=np.exp(-0.5 * (np.array([-2, -1, 0]) / 10) ** 2)))
    assert np.isclose(ahead_smooth[0], np.average([0, 4, -4, 4, -4], weights=np.exp(-0.5 * (np.arange(-2, 3) / 10) ** 2)))
    with pytest.raises(ValueError, match="smoothing.mode"):
        from jetson_stabilizer.config import apply_overrides
        apply_overrides(config, ["smoothing.mode=kalman"])


def test_window_intent_narrows_sigma_only_during_turns():
    from jetson_stabilizer.config import StabilizerConfig

    config = StabilizerConfig()
    config.smoothing.mode = "window"
    config.smoothing.window_intent_adaptive = True
    trajectory = OneEuroTrajectory(config, (320, 180))
    assert trajectory.window_sigma(1 / 30) == config.smoothing.window_sigma_frames
    trajectory.rotation_intent = 1.0
    assert trajectory.window_sigma(1 / 30) < 1.0


def test_live_api_lookahead_matches_pipeline_and_capture_keeps_raw_frames_aligned(tmp_path):
    from jetson_stabilizer.api import StabilizedCapture, Stabilizer
    from jetson_stabilizer.config import StabilizerConfig
    from jetson_stabilizer.causal_global_stabilization.pipeline import StabilizationPipeline

    frames = _shaky_frames()
    config = StabilizerConfig()
    config.smoothing.mode = "window"
    config.smoothing.window_lookahead_frames = 3

    stabilizer = Stabilizer(config, foreground_guard=False)
    assert stabilizer.lookahead == 3
    returned = [stabilizer.process_result(frame, 1 / 30) for frame in frames]
    assert [r is None for r in returned[:4]] == [False, True, True, True]
    api_frames = [r.frame for r in returned if r is not None] + [r.frame for r in stabilizer.flush()]

    pipeline = StabilizationPipeline(config, foreground_guard=False)
    expected = [r.frame for r in (pipeline.process(f, 1 / 30) for f in frames) if r is not None]
    expected += [r.frame for r in pipeline.flush()]
    assert len(api_frames) == len(frames)
    assert all(np.array_equal(a, b) for a, b in zip(api_frames, expected))

    # Each frame gets a distinct mark so the raw frame paired with each output can be identified.
    path = tmp_path / "shaky.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 180))
    for index, frame in enumerate(frames):
        marked = frame.copy()
        marked[:8, :8] = index * 10
        writer.write(marked)
    writer.release()
    with StabilizedCapture(path, config=config, overrides={"capture.backend": "file", "capture.threaded": False},
                           foreground_guard=False) as capture:
        marks = []
        while True:
            ok, stable = capture.read()
            if not ok:
                break
            assert stable is not None
            marks.append(int(round(capture.last_raw_frame[:8, :8].mean() / 10)))
    assert marks == list(range(len(frames)))


def test_dis_backend_recovers_translation_and_shares_quality_gates():
    from jetson_stabilizer.causal_global_stabilization.foreground_guard import ForegroundGuardedEstimator

    config = load_config("jetson_stabilizer/profiles/jetson.yaml")
    config.motion.backend = "dis"
    config.motion.estimate_width, config.motion.estimate_height = 320, 180
    rng = np.random.default_rng(3)
    frame = cv2.GaussianBlur(rng.integers(0, 256, (180, 320), dtype=np.uint8), (5, 5), 0)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 3], [0, 1, -2]]), (320, 180),
                             borderMode=cv2.BORDER_REFLECT_101)
    for estimator in (GridMotionEstimator(config), ForegroundGuardedEstimator(config)):
        estimate = estimator.estimate(frame, shifted, (1280, 720))
        assert estimate.accepted and estimate.method.startswith("features")
        # 3 / -2 estimate pixels at 320x180 are 12 / -8 pixels at 1280x720.
        assert estimate.matrix[0, 2] == pytest.approx(12.0, abs=0.6)
        assert estimate.matrix[1, 2] == pytest.approx(-8.0, abs=0.6)
        assert estimate.tracks >= 800
    noise = rng.integers(0, 256, (180, 320), dtype=np.uint8)
    rejected = GridMotionEstimator(config)._estimate_features(
        frame, noise, GridMotionEstimator(config)._dense_grid_points(frame), (1280, 720))
    assert not rejected.accepted
    with pytest.raises(ValueError):
        from jetson_stabilizer.config import apply_overrides
        apply_overrides(config, ["motion.backend=raft"])
