"""Known image corruptions must be caught without reading stabilizer telemetry."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from jetson_stabilizer.benchmarking.benchmark_objective import (
    calibration_frames, camera_matrix, make_scene, stimulus, validate_protocol,
)
from jetson_stabilizer.benchmarking.benchmark_synthetic import make_texture
from jetson_stabilizer.benchmarking.synthetic_render_metrics import (
    RenderedObserver, assess, geometric_coverage, landmark_geometry, summarize,
)


@pytest.fixture
def scene():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    return make_texture(640, 360, np.random.default_rng(11))


@pytest.fixture
def limits():
    protocol = yaml.safe_load(Path("configs/experiments/objective_validation.yaml").read_text())
    return dict(protocol["limits"], resolution=protocol["resolution"])


def observation(observer, scene, output, frame, target=None, intended=None):
    target = scene if target is None else target
    intended = np.zeros(3) if intended is None else intended
    row = observer.observe(target, target, output, np.full(scene.shape[:2], 255, np.uint8),
                           camera_matrix(intended, (640, 360)), 0)
    row.update(frame=frame, segment=0, observable=True,
               intended_pose=intended.tolist(), injected_pose=intended.tolist())
    return row


def test_constant_crop_is_removed_from_motion_but_retained_content_is_measured(scene):
    matrix = np.array([[1.08, 0, -25.6], [0, 1.08, -14.4]], np.float64)
    output = cv2.warpAffine(scene, matrix, (640, 360))
    observer = RenderedObserver((640, 360))
    first = observation(observer, scene, output, 0)
    second = observation(observer, scene, output, 1)
    assert first["output_registered"]
    assert second["output_target_error_px"] < 1
    assert second["source_coverage"] > .999
    assert second["retained_source_area"] == pytest.approx(1 / 1.08 ** 2, abs=.01)
    assert second["aligned_psnr_db"] > 25


def test_coverage_is_stable_for_nearly_coincident_rectangles():
    rng = np.random.default_rng(1)
    for _ in range(100):
        matrix = np.eye(3) + rng.normal(0, 1e-12, (3, 3))
        coverage, retained = geometric_coverage(matrix, (640, 360))
        assert coverage == pytest.approx(1, abs=1e-6)
        assert retained == pytest.approx(1, abs=1e-6)
    coverage, retained = geometric_coverage(np.array([[1., 0., 64.], [0., 1., 0.], [0., 0., 1.]]), (640, 360))
    assert coverage == pytest.approx(.9)
    assert retained == pytest.approx(.9)


def test_pixel_translation_is_detected_without_a_reported_correction(scene):
    observer = RenderedObserver((640, 360))
    observation(observer, scene, scene, 0)
    output = cv2.warpAffine(scene, np.float32([[1, 0, 5], [0, 1, -3]]), (640, 360))
    row = observation(observer, scene, output, 1)
    np.testing.assert_allclose(row["output_pose"][:2], [5, -3], atol=.5)
    assert row["output_target_error_px"] > 5


def test_black_renderer_fails_method_checks_instead_of_invalidating_input_measurement(scene, limits):
    observer = RenderedObserver((640, 360))
    rows = [observation(observer, scene, scene if i == 0 else np.zeros_like(scene), i)
            for i in range(8)]
    metrics = summarize(rows, 0, False, [], limits)
    status, checks = assess(metrics, "stationary", False, limits)
    assert metrics["raw_registration_fraction"] == 1
    assert status == "fail"
    assert checks["input_observer_valid"]
    assert not checks["output_registration"]


def test_frozen_output_cannot_pass_an_intended_pan(scene, limits):
    observer = RenderedObserver((640, 360))
    rows = []
    for index in range(16):
        intended = np.array([2. * index, 0., 0.])
        target = cv2.warpPerspective(scene, camera_matrix(intended, (640, 360)), (640, 360))
        rows.append(observation(observer, scene, scene, index, target, intended))
    metrics = summarize(rows, 0, True, [], limits)
    _, checks = assess(metrics, "pan", True, limits)
    assert metrics["pan_gain"] == pytest.approx(0, abs=.1)
    assert not checks["intent_preserved"]
    assert metrics["target_error_p95_px"] > 20


def test_global_shear_is_not_hidden_by_the_initial_framing_alignment(scene):
    output = cv2.warpAffine(scene, np.float32([[1, .18, -32.4], [0, 1, 0]]), (640, 360))
    observer = RenderedObserver((640, 360))
    row = observation(observer, scene, output, 0)
    assert row["output_registered"]
    assert row["output_distortion"] < .90
    assert row["output_target_error_px"] > 5


def test_empty_comparison_mask_does_not_produce_perfect_image_quality(scene):
    observer = RenderedObserver((640, 360))
    row = observer.observe(scene, scene, scene, np.zeros(scene.shape[:2], np.uint8), np.eye(3), 0)
    assert row["comparison_area_fraction"] == 0
    assert "aligned_psnr_db" not in row


def test_recovery_requires_three_consecutive_good_frames(scene, limits):
    observer = RenderedObserver((640, 360))
    rows = [observation(observer, scene, scene, i) for i in range(10)]
    rows[3]["output_registered"] = False
    rows[5]["output_registered"] = False
    metrics = summarize(rows, 0, False, [3], limits)
    assert metrics["recovery"] == [{"event_frame": 3, "delay_frames": 3}]


def test_protocol_requires_both_guards_and_complete_turns():
    protocol = yaml.safe_load(Path("configs/experiments/objective_validation.yaml").read_text())
    validate_protocol(protocol)
    protocol["guard_modes"] = [False]
    with pytest.raises(ValueError, match="both foreground"):
        validate_protocol(protocol)
    protocol["guard_modes"] = [False, True]
    protocol["frames"] = 120
    with pytest.raises(ValueError, match="seven seconds"):
        validate_protocol(protocol)


def measured_control(limits, oracle):
    size = (640, 360)
    canvas = make_scene(1280, 720, np.random.default_rng(27))
    case = {"motion": "pan" if oracle else "stationary", "effect": "none", "shake": True}
    observer = RenderedObserver(size)
    rng = np.random.default_rng(31)
    zoom = np.array([[1.08, 0, -25.6], [0, 1.08, -14.4]], np.float64)
    rows = []
    for index in range(30):
        raw, target, mask, goal, injected, truth, segment, observable = stimulus(
            [canvas, canvas], None, index, case, rng, size, 30, 30)
        correction = np.vstack((zoom, [0., 0., 1.])) @ truth @ np.linalg.inv(camera_matrix(injected, size))
        output = cv2.warpPerspective(raw, correction, size) if oracle else raw
        row = observer.observe(target, raw, output, mask, truth, segment)
        row.update(frame=index, segment=segment, observable=observable,
                   intended_pose=goal.tolist(), injected_pose=injected.tolist())
        rows.append(row)
    metrics = summarize(rows, 0, True, [], limits)
    return metrics, assess(metrics, case["motion"], True, limits)


def test_known_ideal_render_passes_the_complete_numeric_contract(limits):
    metrics, (status, checks) = measured_control(limits, oracle=True)
    assert metrics["rendered_acceleration_reduction_percent"] > 90
    assert status == "pass", checks


def test_untreated_shake_fails_even_with_valid_coverage_and_good_geometry(limits):
    metrics, (status, checks) = measured_control(limits, oracle=False)
    assert abs(metrics["rendered_acceleration_reduction_percent"]) < 10
    assert checks["input_observer_valid"] and checks["source_coverage"]
    assert status == "fail" and not checks["shake_reduction"]


@pytest.mark.parametrize("blur", [False, True])
def test_landmark_geometry_distinguishes_similarity_and_local_deformation(scene, blur):
    width, height = 640, 360
    if blur:
        scene = cv2.GaussianBlur(scene, (11, 5), 0)
    observer = RenderedObserver((width, height))
    similarity = np.vstack((cv2.getRotationMatrix2D((320, 180), 2., 1.08), [0., 0., 1.]))
    global_output = cv2.warpPerspective(scene, similarity, (width, height))
    mask = np.full((height, width), 255, np.uint8)
    # The initializer is several pixels off, as it can be after noisy ORB matching.
    approximate = similarity.copy()
    approximate[:2, 2] += [4., -3.]
    clean, support = landmark_geometry(scene, global_output, mask, observer.probes, approximate)
    assert clean < 1.0 and support > .85

    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    output = cv2.remap(global_output, x + 8 * np.sin(2 * np.pi * y / height), y, cv2.INTER_LINEAR)
    deformed, support = landmark_geometry(scene, output, mask, observer.probes, approximate)
    assert deformed > 4.0 and support > .65


def test_landmark_protocol_treats_bad_descriptor_correspondences_as_diagnostic(scene, limits, monkeypatch):
    observer = RenderedObserver((640, 360))
    register = observer.register

    def noisy_matches(source, destination):
        match = register(source, destination)
        match.heldout_p95 = 100.
        return match

    monkeypatch.setattr(observer, "register", noisy_matches)
    rows = []
    for frame in range(8):
        row = observer.observe(scene, scene, scene, np.full(scene.shape[:2], 255, np.uint8),
                               np.eye(3), 0, np.eye(3))
        row.update(frame=frame, segment=0, observable=True,
                   intended_pose=[0.] * 3, injected_pose=[0.] * 3)
        rows.append(row)
    revised = dict(limits, max_landmark_residual_p95_px=4., min_landmark_support=.65)
    metrics = summarize(rows, 0, False, [], revised)
    assert metrics["heldout_residual_p95_px"] == 100.
    assert assess(metrics, "stationary", False, limits)[0] == "fail"
    assert assess(metrics, "stationary", False, revised)[0] == "pass"


def test_oracle_sampling_covers_blur_cycle_and_recovery_boundaries():
    selected = calibration_frames({"effect": "blur"}, 240)
    assert {index % 4 for index in selected} == {0, 1, 2, 3}
    assert 120 in calibration_frames({"effect": "scene-cut"}, 240)
    assert {80, 94, 95}.issubset(calibration_frames({"effect": "feature-loss"}, 240))


def test_pan_burst_profile_matches_declared_speed_and_returns_home():
    from jetson_stabilizer.benchmarking.benchmark_objective import canvas_padding, intended
    case = {"motion": "pan_burst", "speed_px_s": 660., "accel_px_s2": 2120.}
    fps = 300.
    path = np.array([intended(i, "pan_burst", fps, case)[0] for i in range(int(8 * fps))])
    velocity = np.diff(path) * fps
    acceleration = np.diff(velocity) * fps
    assert np.max(np.abs(velocity)) == pytest.approx(660., rel=1e-3)
    assert np.max(np.abs(acceleration)) == pytest.approx(2120., rel=1e-2)
    assert path[: int(fps)] == pytest.approx(0.)
    assert path[-int(fps):] == pytest.approx(0., abs=1e-9)
    assert canvas_padding(case) > np.max(np.abs(path))
    for motion in ("stationary", "pan", "turn"):
        assert canvas_padding({"motion": motion}) == 0


def test_pan_burst_protocol_rejects_profiles_that_do_not_fit():
    from jetson_stabilizer.benchmarking.benchmark_objective import validate_protocol
    protocol = yaml.safe_load(Path("configs/experiments/objective_fast_pan.yaml").read_text())
    validate_protocol(protocol)
    protocol["cases"][1]["accel_px_s2"] = 500.
    with pytest.raises(ValueError, match="Pan burst"):
        validate_protocol(protocol)


def test_pan_blur_follows_intended_speed_and_blurs_target_equally():
    from jetson_stabilizer.benchmarking.benchmark_objective import stimulus, validate_protocol
    protocol = yaml.safe_load(Path("configs/experiments/objective_fast_pan_blur.yaml").read_text())
    validate_protocol(protocol)
    size, fps, frames = (640, 360), 30., 240
    rng = np.random.default_rng(0)
    scene = rng.integers(0, 255, (360, 640 * 2 + 2 * 900, 3), dtype=np.uint8)
    sharp, blurred = protocol["cases"][0], protocol["cases"][2]
    cruise = 60  # two seconds in: constant 660 px/s
    def frame(case, index):
        return stimulus([scene, scene], None, index, case, np.random.default_rng(1), size, fps, frames)
    image_sharp, target_sharp = frame(sharp, cruise)[:2]
    image_blur, target_blur = frame(blurred, cruise)[:2]
    horizontal = lambda image: np.abs(np.diff(image.astype(float), axis=1)).mean()
    assert horizontal(image_blur) < .5 * horizontal(image_sharp)
    assert horizontal(target_blur) < .5 * horizontal(target_sharp)
    assert np.array_equal(frame(blurred, 0)[0], frame(sharp, 0)[0])  # at rest: no blur
    protocol["cases"][1]["shutter_fraction"] = 0.
    with pytest.raises(ValueError, match="shutter"):
        validate_protocol(protocol)


def test_parallax_moves_near_band_faster_and_masks_it():
    from jetson_stabilizer.benchmarking.benchmark_objective import stimulus, validate_protocol
    protocol = yaml.safe_load(Path("configs/experiments/objective_fast_pan_parallax.yaml").read_text())
    validate_protocol(protocol)
    size, fps, frames = (640, 360), 30., 240
    rng = np.random.default_rng(0)
    scene = rng.integers(0, 255, (720, 640 * 2 + 2 * 900, 3), dtype=np.uint8)
    near = rng.integers(0, 255, (720, 640 * 2 + 2 * 1900, 3), dtype=np.uint8)
    plain, strong = protocol["cases"][0], protocol["cases"][2]
    top = int(round(360 * (1 - strong["near_fraction"])))
    def frame(case, index):
        return stimulus([scene, scene], None, index, case, np.random.default_rng(1), size, fps, frames,
                        near)
    image_plain, target_plain, mask_plain = frame(plain, 60)[:3]
    image_near, target_near, mask_near = frame(strong, 60)[:3]
    assert np.array_equal(image_near[:top], image_plain[:top])
    assert np.array_equal(target_near, target_plain)
    assert not mask_near[top:].any() and mask_near[:top].all() and mask_plain.all()
    # At rest the near layer is aligned with its own canvas; mid-pan it is displaced
    # (parallax_factor - 1) x the background pan relative to that.
    rest, moving = frame(strong, 0)[0][top:], image_near[top:]
    assert not np.array_equal(rest, moving)
    strong["parallax_factor"] = 1.
    with pytest.raises(ValueError, match="Parallax"):
        validate_protocol(protocol)


def test_looming_patch_grows_centred_and_is_masked():
    from jetson_stabilizer.benchmarking.benchmark_objective import canvas_padding, stimulus, validate_protocol
    protocol = yaml.safe_load(Path("configs/experiments/objective_looming.yaml").read_text())
    validate_protocol(protocol)
    case = next(c for c in protocol["cases"] if c["effect"] == "looming")
    size, fps, frames = (640, 360), 30., 240
    rng = np.random.default_rng(0)
    pad = canvas_padding(case)
    scene = rng.integers(0, 255, (720, 640 * 2 + 2 * pad, 3), dtype=np.uint8)
    patch = rng.integers(0, 255, (180, 213, 3), dtype=np.uint8)
    masks = [stimulus([scene, scene], patch, i, case, np.random.default_rng(1), size, fps, frames)[2] for i in (0, 30, 59, 60)]
    covered = [float((m == 0).mean()) for m in masks]
    assert covered[0] < covered[1] < covered[2] and np.isclose(covered[3], covered[0])
    assert covered[2] < 0.55 and masks[2][180, 320] == 0 and masks[2][5, 5] == 255
