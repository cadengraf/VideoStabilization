import numpy as np

from jetson_stabilizer.benchmarking.paper.paper_metrics import (
    Registration, camera_path, composed_similarity_path,
)


def test_composed_path_matches_matrix_ground_truth_for_turning_translation():
    size = (640, 360)
    center = np.array([320., 180., 1.])
    angle = np.pi / 180
    cosine, sine = np.cos(angle), np.sin(angle)
    linear = np.array([[cosine, -sine], [sine, cosine]]) * 1.001
    step = np.eye(3)
    step[:2, :2] = linear
    step[:2, 2] = center[:2] - linear @ center[:2] + [.2, 1.]
    registration = Registration(step, 120, 100, 100 / 120)
    registrations = [registration] * 90
    registrations[7] = None
    path = composed_similarity_path(registrations, size)
    expected = np.array([(np.linalg.matrix_power(step, i) @ center - center)[:2]
                         for i in range(91)])
    np.testing.assert_allclose(path[:, :2] * np.hypot(*size), expected, atol=1e-10)
    np.testing.assert_allclose(path[:, 2], np.arange(91) * angle)
    assert not np.isclose(camera_path(registrations, size)[-1, 0], path[-1, 0])


def _similarity_registration(dx, dy, angle, scale, size=(640, 360)):
    center = np.array(size, float) / 2
    cosine, sine = np.cos(angle), np.sin(angle)
    linear = np.array([[cosine, -sine], [sine, cosine]]) * scale
    step = np.eye(3)
    step[:2, :2] = linear
    step[:2, 2] = center - linear @ center + [dx, dy]
    return Registration(step, 120, 100, 100 / 120)


def test_local_composed_metrics_have_no_lever_arm():
    from jetson_stabilizer.benchmarking.paper.paper_metrics import (
        high_frequency_path_rms, local_composed_path_metrics, motion_shock_p95_px)
    size = (640, 360)
    rng = np.random.default_rng(3)
    jitter = rng.normal(0, [1.5, 1.5, np.radians(.2), .002], (240, 4))
    # Same jitter; the second clip first drifts far away (long pan + zoom drift).
    near = [_similarity_registration(*j[:2], j[2], np.exp(j[3])) for j in jitter]
    travel = [_similarity_registration(40., 0., 0., 1.03) for _ in range(90)]
    far = travel + near
    local_near = local_composed_path_metrics(near, size, 30.)
    local_far = local_composed_path_metrics(far, size, 30.)
    tail = slice(len(travel) + 20, None)
    # Score the shared jitter section only: per-frame shocks in local
    # coordinates do not depend on how far the camera travelled before.
    global_near = composed_similarity_path(near, size)
    global_far = composed_similarity_path(far, size)
    assert motion_shock_p95_px(global_far[tail], size) > 20 * motion_shock_p95_px(global_near[20:], size)
    assert abs(local_far["shock_p95_px"] - local_near["shock_p95_px"]) < .15 * local_near["shock_p95_px"]
    # Without a lever arm (small motion near the origin) both metrics agree.
    assert abs(local_near["hf"] - high_frequency_path_rms(global_near, 30.)) < .1 * local_near["hf"]
    assert abs(local_near["shock_p95_px"] - motion_shock_p95_px(global_near, size)) < .1 * local_near["shock_p95_px"]
