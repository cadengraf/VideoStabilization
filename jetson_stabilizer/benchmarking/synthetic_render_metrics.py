"""Observe rendered pixels against known planar scene references.

No stabilizer pose, correction, warp, confidence or validity log enters this
observer. ORB provides global registration and a starting point for local
tracking of known probe locations.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

@dataclass
class Match:
    matrix: np.ndarray
    heldout_p95: float
    coverage: float


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, np.float64)[None], matrix)[0]


def pose(matrix: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Center translation in pixels and local orientation in radians."""
    center = np.array(size, dtype=float) / 2
    sample = project(matrix, np.array([center, center + [1, 0]]))
    direction = sample[1] - sample[0]
    return np.array([*(sample[0] - center), np.arctan2(direction[1], direction[0])])


def clipped_area(polygon: np.ndarray, size: tuple[int, int]) -> float:
    """Double-precision rectangle clipping, including nearly coincident edges."""
    vertices = list(np.asarray(polygon, dtype=np.float64))
    for axis, bound, sign in ((0, 0., 1), (0, float(size[0]), -1),
                               (1, 0., 1), (1, float(size[1]), -1)):
        if not vertices:
            return 0.
        clipped = []
        previous = vertices[-1]
        previous_inside = sign * (previous[axis] - bound) >= -1e-8
        for current in vertices:
            inside = sign * (current[axis] - bound) >= -1e-8
            if inside != previous_inside:
                fraction = (bound - previous[axis]) / (current[axis] - previous[axis])
                intersection = previous + fraction * (current - previous)
                intersection[axis] = bound
                clipped.append(intersection)
            if inside:
                clipped.append(current)
            previous, previous_inside = current, inside
        vertices = clipped
    if len(vertices) < 3:
        return 0.
    points = np.asarray(vertices)
    return float(abs(np.dot(points[:, 0], np.roll(points[:, 1], 1))
                     - np.dot(points[:, 1], np.roll(points[:, 0], 1))) * .5)


def geometric_coverage(matrix: np.ndarray, size: tuple[int, int]) -> tuple[float, float]:
    width, height = size
    corners = np.array([[0., 0.], [width, 0.], [width, height], [0., height]])
    area = width * height
    return (float(np.clip(clipped_area(project(matrix, corners), size) / area, 0, 1)),
            float(np.clip(clipped_area(project(np.linalg.inv(matrix), corners), size) / area, 0, 1)))


def landmark_geometry(raw, output, background_mask, points, initial):
    """Fit a global similarity on some probes and measure the remaining ones."""
    height, width = raw.shape[:2]
    source = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    destination = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
    # Align approximately before tracking so zoom and rotation do not change
    # patch shape. The fitted similarity below can absorb seed-pose errors.
    aligned = cv2.warpPerspective(destination, np.linalg.inv(initial), (width, height))
    support = cv2.erode(background_mask, np.ones((25, 25), np.uint8))
    projected = project(initial, points)
    interior = np.all((points > 14) & (points < [width - 15, height - 15]), axis=1)
    interior &= np.all((projected > 14) & (projected < [width - 15, height - 15]), axis=1)
    indices = np.flatnonzero(interior)
    xy = np.rint(points[indices]).astype(int)
    indices = indices[support[xy[:, 1], xy[:, 0]] != 0]
    if len(indices) < 8:
        return None, 0.
    before = points[indices].astype(np.float32).reshape(-1, 1, 2)
    settings = dict(winSize=(21, 21), maxLevel=1,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    after, forward, _ = cv2.calcOpticalFlowPyrLK(source, aligned, before, None, **settings)
    if after is None:
        return None, 0.
    back, backward, _ = cv2.calcOpticalFlowPyrLK(aligned, source, after, None, **settings)
    if back is None:
        return None, 0.
    valid = (forward.ravel() != 0) & (backward.ravel() != 0)
    valid &= np.linalg.norm((before - back).reshape(-1, 2), axis=1) <= 1.
    holdout = indices % 2 == 0
    train, test = valid & ~holdout, valid & holdout
    fraction = float(np.mean(valid))
    if np.count_nonzero(train) < 6 or np.count_nonzero(test) < 6:
        return None, fraction
    before = before.reshape(-1, 2)
    measured = project(initial, after.reshape(-1, 2))
    fit, _ = cv2.estimateAffinePartial2D(before[train], measured[train],
                                        method=cv2.RANSAC, ransacReprojThreshold=2.)
    if fit is None:
        return None, fraction
    predicted = before[test] @ fit[:, :2].T + fit[:, 2]
    residuals = np.linalg.norm(predicted - measured[test], axis=1)
    return float(np.percentile(residuals, 95)), fraction


class RenderedObserver:
    def __init__(self, size: tuple[int, int]):
        self.size = size
        self.orb = cv2.ORB_create(nfeatures=1200, edgeThreshold=15, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        width, height = size
        self.grid = np.array([(x, y) for y in np.linspace(height * .2, height * .8, 5)
                              for x in np.linspace(width * .2, width * .8, 7)])
        self.probes = np.array([(x, y) for y in np.linspace(height * .17, height * .83, 7)
                                for x in np.linspace(width * .17, width * .83, 9)])
        self.anchors: dict[tuple[int, str], np.ndarray] = {}

    def features(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return self.orb.detectAndCompute(gray, None)

    def register(self, source_features, destination_features) -> Match | None:
        source_points, first = source_features
        destination_points, second = destination_features
        if first is None or second is None:
            return None
        pairs = self.matcher.knnMatch(first, second, k=2)
        reverse = {a.queryIdx: a.trainIdx for pair in self.matcher.knnMatch(second, first, k=2)
                   if len(pair) == 2 for a, b in [pair] if a.distance < .78 * b.distance}
        good = [a for pair in pairs if len(pair) == 2
                for a, b in [pair] if a.distance < .78 * b.distance
                and reverse.get(a.trainIdx) == a.queryIdx
                and source_points[a.queryIdx].octave <= 1
                and destination_points[a.trainIdx].octave <= 1]
        if len(good) < 40:
            return None
        # A spatially interleaved quarter is never used to fit the homography.
        good.sort(key=lambda m: (source_points[m.queryIdx].pt[1], source_points[m.queryIdx].pt[0]))
        source = np.float32([source_points[m.queryIdx].pt for m in good])
        destination = np.float32([destination_points[m.trainIdx].pt for m in good])
        heldout = np.arange(len(good)) % 4 == 0
        matrix, inliers = cv2.findHomography(source[~heldout], destination[~heldout],
                                            cv2.RANSAC, 2.0, maxIters=2000, confidence=.995)
        if matrix is None or inliers is None or np.mean(inliers) < .4:
            return None
        if (not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) < 1e-10
                or abs(matrix[2, 2]) < 1e-10):
            return None
        matrix /= matrix[2, 2]
        errors = np.linalg.norm(project(matrix, source[heldout]) - destination[heldout], axis=1)
        fit_points = source[~heldout][inliers.ravel() > 0]
        if len(fit_points) < 16:
            return None
        area = cv2.contourArea(cv2.convexHull(fit_points)) / np.prod(self.size)
        return Match(matrix, float(np.percentile(errors, 95)), float(area))

    def observe(self, target: np.ndarray, raw: np.ndarray, output: np.ndarray,
                background_mask: np.ndarray, intended_matrix: np.ndarray,
                segment: int, target_to_raw: np.ndarray | None = None) -> dict:
        if raw.shape != target.shape or output.shape != target.shape:
            raise ValueError("Input, output and target dimensions must agree")
        target_features = self.features(target)
        raw_match = self.register(target_features, self.features(raw))
        output_match = self.register(target_features, self.features(output))
        row = {"raw_registered": raw_match is not None,
               "output_registered": output_match is not None}
        for arm, match in (("raw", raw_match), ("output", output_match)):
            if match is None:
                continue
            # Remove a single constant similarity framing per scene. Removing
            # an arbitrary homography here would hide a sheared/bent renderer.
            if (segment, arm) not in self.anchors:
                u, singular, vt = np.linalg.svd(match.matrix[:2, :2])
                linear = float(np.mean(singular)) * (u @ vt)
                center = np.array(self.size) * .5
                anchor = np.eye(3)
                anchor[:2, :2] = linear
                anchor[:2, 2] = project(match.matrix, center[None])[0] - linear @ center
                self.anchors[segment, arm] = anchor
            anchor = self.anchors[segment, arm]
            residual = np.linalg.inv(anchor) @ match.matrix
            actual = residual @ intended_matrix
            row[f"{arm}_pose"] = pose(actual, self.size).tolist()
            row[f"{arm}_target_error_px"] = float(np.sqrt(np.mean(np.sum(
                (project(residual, self.grid) - self.grid) ** 2, axis=1))))
            row[f"{arm}_heldout_p95_px"] = match.heldout_p95
            row[f"{arm}_match_coverage"] = match.coverage
            singular = np.linalg.svd(match.matrix[:2, :2], compute_uv=False)
            row[f"{arm}_distortion"] = float(singular[-1] / singular[0])
        if raw_match is None or output_match is None:
            return row

        input_to_output = output_match.matrix @ np.linalg.inv(raw_match.matrix)
        if target_to_raw is not None:
            error, support = landmark_geometry(raw, output, background_mask,
                                               project(target_to_raw, self.probes), input_to_output)
            row["landmark_support_fraction"] = support
            if error is not None:
                row["landmark_residual_p95_px"] = error
        valid, retained = geometric_coverage(input_to_output, self.size)
        row.update(source_coverage=valid, retained_source_area=retained)
        aligned = cv2.warpPerspective(target, output_match.matrix, self.size)
        target_support = cv2.warpPerspective(np.full(target.shape[:2], 255, np.uint8),
                                             output_match.matrix, self.size,
                                             flags=cv2.INTER_NEAREST)
        source_support = cv2.warpPerspective(background_mask, input_to_output, self.size,
                                             flags=cv2.INTER_NEAREST)
        mask = cv2.erode(np.minimum(target_support, source_support), np.ones((5, 5), np.uint8)) > 0
        row["comparison_area_fraction"] = float(np.mean(mask))
        if np.any(mask):
            difference = aligned[mask].astype(float) - output[mask].astype(float)
            mse = float(np.mean(difference ** 2))
            row["aligned_psnr_db"] = min(100., float(10 * np.log10(255 ** 2 / max(mse, 1e-12))))
        return row


def summarize(rows: list[dict], warmup: int, shake: bool, recovery_events: list[int],
              limits: dict) -> dict:
    eligible = [r for r in rows if r["frame"] >= warmup and r["observable"]]
    if not eligible:
        raise ValueError("No observable measurement frames")
    paired = [r for r in eligible if r["raw_registered"] and r["output_registered"]]
    result = {
        "frames": len(rows), "observable_measurement_frames": len(eligible),
        "unobservable_input_frames": sum(not r["observable"] for r in rows),
        "raw_registration_fraction": sum(r["raw_registered"] for r in eligible) / len(eligible),
        "output_registration_fraction": sum(r["output_registered"] for r in eligible) / len(eligible),
    }

    def aggregate(key, percentile=None):
        values = [r[key] for r in paired if key in r]
        if not values:
            return None
        return float(np.mean(values) if percentile is None else np.percentile(values, percentile))

    for name, key, percentile in (
        ("target_error_p95_px", "output_target_error_px", 95),
        ("heldout_residual_p95_px", "output_heldout_p95_px", 95),
        ("landmark_residual_p95_px", "landmark_residual_p95_px", 95),
        ("landmark_support_p05", "landmark_support_fraction", 5),
        ("match_coverage_p05", "output_match_coverage", 5),
        ("distortion_p05", "output_distortion", 5),
        ("aligned_psnr_p05_db", "aligned_psnr_db", 5),
        ("source_coverage_p05", "source_coverage", 5),
        ("retained_source_area_p05", "retained_source_area", 5),
        ("comparison_area_p05", "comparison_area_fraction", 5),
    ):
        result[name] = aggregate(key, percentile)

    errors = {arm: [] for arm in ("raw", "output")}
    increments = {arm: [] for arm in ("raw", "output", "intended")}
    calibration = [np.linalg.norm(np.asarray(r["raw_pose"])[:2] - np.asarray(r["injected_pose"])[:2])
                   for r in eligible if r["raw_registered"]]
    rotation_errors = []
    edge_scale = np.hypot(*limits["resolution"]) * .5
    previous = previous_previous = None
    accelerations = {arm: [] for arm in ("raw", "output")}
    for row in rows:
        usable = row in eligible and row["raw_registered"] and row["output_registered"]
        if not usable:
            previous = previous_previous = None
            continue
        truth = np.asarray(row["intended_pose"])
        rotation_errors.append(abs(float(np.degrees(row["output_pose"][2] - truth[2]))))
        for arm in errors:
            errors[arm].append(np.asarray(row[f"{arm}_pose"]) - truth)
        contiguous = (previous is not None and previous["segment"] == row["segment"]
                      and previous["frame"] + 1 == row["frame"])
        if contiguous:
            increments["intended"].append(truth - np.asarray(previous["intended_pose"]))
            for arm in errors:
                increments[arm].append(np.asarray(row[f"{arm}_pose"]) - previous[f"{arm}_pose"])
            if previous_previous is not None:
                for arm in errors:
                    acceleration = (np.asarray(row[f"{arm}_pose"]) - truth
                                    - 2 * (np.asarray(previous[f"{arm}_pose"]) - previous["intended_pose"])
                                    + np.asarray(previous_previous[f"{arm}_pose"])
                                    - previous_previous["intended_pose"])
                    acceleration[2] *= edge_scale
                    accelerations[arm].append(acceleration)
            previous_previous = previous
        else:
            previous_previous = None
        previous = row
    result["input_observer_translation_mae_px"] = float(np.mean(calibration)) if calibration else None
    result["rotation_error_p95_deg"] = float(np.percentile(rotation_errors, 95)) if rotation_errors else None
    rms = {arm: float(np.sqrt(np.mean(np.sum(np.asarray(values) ** 2, axis=1)))) if values else None
           for arm, values in accelerations.items()}
    result["acceleration_samples"] = len(accelerations["output"])
    result["input_residual_acceleration_rms_px"] = rms["raw"]
    result["output_residual_acceleration_rms_px"] = rms["output"]
    result["rendered_acceleration_reduction_percent"] = (
        100 * (1 - rms["output"] / rms["raw"])
        if shake and rms["raw"] is not None and rms["raw"] > 1e-6 and rms["output"] is not None else None)
    for name, axes, threshold in (("pan_gain", slice(0, 2), 1e-5),
                                   ("turn_gain", slice(2, 3), np.radians(.1))):
        result[name] = None
        if increments["intended"]:
            intended = np.asarray(increments["intended"])[:, axes]
            output = np.asarray(increments["output"])[:, axes]
            active = np.linalg.norm(intended, axis=1) > threshold
            denominator = float(np.sum(intended[active] ** 2))
            if denominator > 1e-10:
                result[name] = float(np.sum(intended[active] * output[active]) / denominator)
    result["introduced_motion_rms_px"] = None
    if not shake and errors["output"]:
        motion = np.asarray(errors["output"])
        motion[:, 2] *= edge_scale
        result["introduced_motion_rms_px"] = float(np.sqrt(np.mean(np.sum(
            (motion - np.mean(motion, axis=0)) ** 2, axis=1))))

    recovery = []
    by_frame = {r["frame"]: r for r in rows}
    for event in recovery_events:
        delay = None
        for frame in range(event, len(rows) - 2):
            window = [by_frame[i] for i in range(frame, frame + 3)]
            if all(r["observable"] and r["output_registered"]
                   and r.get("output_target_error_px", float("inf")) <= limits["max_target_error_p95_px"]
                   for r in window):
                delay = frame - event
                break
        recovery.append({"event_frame": event, "delay_frames": delay})
    result["recovery"] = recovery
    return result


def assess(metrics: dict, motion: str, shake: bool, limits: dict) -> tuple[str, dict]:
    def minimum(key, value):
        return metrics.get(key) is not None and metrics[key] >= value

    def maximum(key, value):
        return metrics.get(key) is not None and metrics[key] <= value

    measurement = (minimum("raw_registration_fraction", limits["min_registration_fraction"])
                   and maximum("input_observer_translation_mae_px", limits["max_input_observer_error_px"]))
    checks = {
        "output_registration": minimum("output_registration_fraction", limits["min_registration_fraction"]),
        "target_path_error": maximum("target_error_p95_px", limits["max_target_error_p95_px"]),
        "rotation_error": maximum("rotation_error_p95_deg", limits["max_rotation_error_p95_deg"]),
        "local_geometry": maximum("heldout_residual_p95_px", limits["max_heldout_residual_p95_px"]),
        "match_support": minimum("match_coverage_p05", limits["min_match_coverage"]),
        "global_geometry": minimum("distortion_p05", limits["min_distortion"]),
        "image_fidelity": minimum("aligned_psnr_p05_db", limits["min_aligned_psnr_db"]),
        "source_coverage": minimum("source_coverage_p05", limits["min_source_coverage"]),
        "retained_content": minimum("retained_source_area_p05", limits["min_retained_source_area"]),
        "comparison_area": minimum("comparison_area_p05", limits["min_comparison_area"]),
        "recovery": all(event["delay_frames"] is not None
                        and event["delay_frames"] <= limits["max_recovery_frames"]
                        for event in metrics["recovery"]),
    }
    if "max_landmark_residual_p95_px" in limits:
        checks["local_geometry"] = maximum("landmark_residual_p95_px",
                                            limits["max_landmark_residual_p95_px"])
        checks["landmark_support"] = minimum("landmark_support_p05", limits["min_landmark_support"])
    if shake:
        checks["shake_reduction"] = minimum("rendered_acceleration_reduction_percent",
                                             limits["min_acceleration_reduction_percent"])
    else:
        checks["no_added_motion"] = maximum("introduced_motion_rms_px", limits["max_introduced_motion_rms_px"])
    gain_key = ("pan_gain" if motion in {"pan", "pan_burst"} else
                "turn_gain" if motion == "turn" else None)
    if gain_key:
        checks["intent_preserved"] = (minimum(gain_key, limits["min_intent_gain"])
                                       and maximum(gain_key, limits["max_intent_gain"]))
    return ("measurement_invalid" if not measurement else "pass" if all(checks.values()) else "fail",
            {"input_observer_valid": measurement, **checks})
