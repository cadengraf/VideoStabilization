"""Known-motion suite with pixel-only output measurement and both guard modes."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import yaml

from jetson_stabilizer.benchmarking.benchmark_synthetic import make_texture
from jetson_stabilizer.benchmarking.research_cycle import ROOT, sha, verify, write_json
from jetson_stabilizer.benchmarking.synthetic_render_metrics import RenderedObserver, assess, summarize
from jetson_stabilizer.causal_global_stabilization.pipeline import StabilizationPipeline
from jetson_stabilizer.config import apply_overrides, config_dict, load_config


# A pan burst rests, pans one way, rests, pans back and rests. Each pan has a
# trapezoidal velocity profile so the start and stop accelerations are explicit.
PAN_BURST_STARTS = (1.0, 3.5)
PAN_BURST_DURATION = 1.5


def trapezoid_distance(time: float, speed: float, acceleration: float, duration: float) -> float:
    """Distance travelled by an accelerate/cruise/decelerate profile at ``time``."""
    time = min(max(time, 0.), duration)
    ramp = speed / acceleration
    total = speed * (duration - ramp)
    if time < ramp:
        return .5 * acceleration * time * time
    if time < duration - ramp:
        return .5 * acceleration * ramp * ramp + speed * (time - ramp)
    return total - .5 * acceleration * (duration - time) ** 2


def pan_burst_extent(case: dict) -> float:
    return trapezoid_distance(PAN_BURST_DURATION, case["speed_px_s"], case["accel_px_s2"],
                              PAN_BURST_DURATION)


def canvas_padding(case: dict) -> int:
    """Extra horizontal scene width for long pans; zero keeps legacy scenes byte-identical."""
    return int(np.ceil(pan_burst_extent(case))) + 32 if case["motion"] == "pan_burst" else 0


def near_padding(case: dict) -> int:
    """Width the faster near layer of a parallax case needs beyond the frame."""
    return int(np.ceil(case["parallax_factor"] * pan_burst_extent(case))) + 32


def intended(index: int, motion: str, fps: float, case: dict | None = None) -> np.ndarray:
    time = index / fps
    if motion == "stationary":
        return np.zeros(3)
    if motion == "pan":
        return np.array([9.6 * time, 2.4 * time, 0.])
    if motion == "turn":
        # Two 15-degree/s deliberate turns and explicit stationary intervals.
        if time < 1:
            angle = 0.
        elif time < 3:
            angle = 15 * (time - 1)
        elif time < 4:
            angle = 30.
        elif time < 6:
            angle = 30 - 15 * (time - 4)
        else:
            angle = 0.
        return np.array([0., 0., np.radians(angle)])
    if motion == "pan_burst":
        speed, acceleration = case["speed_px_s"], case["accel_px_s2"]
        forward = trapezoid_distance(time - PAN_BURST_STARTS[0], speed, acceleration, PAN_BURST_DURATION)
        back = trapezoid_distance(time - PAN_BURST_STARTS[1], speed, acceleration, PAN_BURST_DURATION)
        return np.array([forward - back, 0., 0.])
    raise ValueError(f"Unknown motion: {motion}")


def camera_matrix(value: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Independent construction; does not call the stabilizer's geometry code."""
    matrix = np.eye(3)
    matrix[:2] = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2),
                                       -float(np.degrees(value[2])), 1.)
    matrix[:2, 2] += value[:2]
    return matrix


def make_scene(width, height, rng):
    """Distribute distinct coarse corners so a planar fixture is observable."""
    scene = make_texture(width, height, rng)
    for y in range(24, height - 24, 48):
        for x in range(24, width - 24, 48):
            color = tuple(int(v) for v in rng.integers(20, 236, 3))
            dx, dy = rng.integers(-9, 10, 2)
            cv2.rectangle(scene, (x - 9, y - 9), (x + 9, y + 9), color, -1)
            cv2.line(scene, (x - 12, y + int(dy)), (x + int(dx), y + 12), (250, 250, 250), 3)
            cv2.circle(scene, (x + int(dx), y + int(dy)), 3, (5, 5, 5), -1)
    return scene


def calibration_frames(case, frames):
    # Eleven is coprime with the four-frame blur cycle. Always include scene
    # starts, so calibration cannot accidentally remove an initial shake step.
    selected = set(range(0, frames, 11))
    if case["effect"] == "scene-cut":
        selected.add(frames // 2)
    if case["effect"] == "feature-loss":
        selected.update((frames // 3, frames // 3 + 14, frames // 3 + 15))
    return selected


def stimulus(scene, patch, index, case, rng, size, fps, frames, near=None):
    width, height = size
    cut = frames // 2
    segment = int(case["effect"] == "scene-cut" and index >= cut)
    local_index = index - cut if segment else index
    goal = intended(local_index, case["motion"], fps, case)
    shake = np.zeros(3)
    if case["shake"] and local_index > 0:
        shake = rng.normal(0., [3.2, 2.2, np.radians(.36)])
    injected = goal + shake
    pad = canvas_padding(case)
    crop = np.array([[1., 0., -width / 2 - pad], [0., 1., -height / 2], [0., 0., 1.]])
    truth = camera_matrix(goal, size)
    image = cv2.warpPerspective(scene[segment], camera_matrix(injected, size) @ crop, size)
    target = cv2.warpPerspective(scene[segment], truth @ crop, size)
    mask = np.full((height, width), 255, np.uint8)
    observable = True
    if case["effect"] == "foreground":
        ph, pw = patch.shape[:2]
        left = int((index * 5) % (width + pw) - pw)
        top = height // 2 - ph // 2
        x0, x1 = max(0, left), min(width, left + pw)
        if x1 > x0:
            image[top:top + ph, x0:x1] = patch[:, x0 - left:x1 - left]
            mask[top:top + ph, x0:x1] = 0
    elif case["effect"] == "looming":
        # An object approaching the camera: a centred textured patch that grows
        # from 20% to 50% of the frame width over each two-second cycle. Its
        # features fit a zoom with no pan, unlike the panning background. It is
        # excluded from scoring like the moving foreground patch.
        cycle = int(round(2. * fps))
        fraction = .20 + .30 * (index % cycle) / max(cycle - 1, 1)
        pw = int(round(width * fraction))
        ph = min(height, int(round(pw * patch.shape[0] / patch.shape[1])))
        grown = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_LINEAR)
        left, top = (width - pw) // 2, (height - ph) // 2
        image[top:top + ph, left:left + pw] = grown
        mask[top:top + ph, left:left + pw] = 0
    elif case["effect"] == "blur":
        length = 7 + 2 * (index % 4)
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2] = 1. / length
        image = cv2.filter2D(image, -1, kernel)
        target = cv2.filter2D(target, -1, kernel)
    elif case["effect"] == "pan-blur":
        # Exposure blur from the intended pan: the camera moves this many
        # pixels while the shutter is open. The target receives the same
        # kernel so acquisition blur is not scored as rendering damage.
        previous = intended(local_index - 1, case["motion"], fps, case) if local_index else goal
        length = int(round(case["shutter_fraction"] * abs(goal[0] - previous[0])))
        if length > 1:
            kernel = np.zeros((length, length), np.float32)
            kernel[length // 2] = 1. / length
            image = cv2.filter2D(image, -1, kernel)
            target = cv2.filter2D(target, -1, kernel)
    elif case["effect"] == "parallax":
        # A near layer (bottom band of the frame) pans parallax_factor times as
        # far as the distant background, which defines the intended path. Both
        # layers share the handheld shake (rotational jitter has no parallax).
        # The band is excluded from scoring like the moving foreground patch.
        near_pad = near_padding(case)
        near_pose = injected.copy()
        near_pose[0] += (case["parallax_factor"] - 1.) * goal[0]
        near_crop = np.array([[1., 0., -width / 2 - near_pad], [0., 1., -height / 2], [0., 0., 1.]])
        near_view = cv2.warpPerspective(near, camera_matrix(near_pose, size) @ near_crop, size)
        top = int(round(height * (1. - case["near_fraction"])))
        image[top:] = near_view[top:]
        mask[top:] = 0
    elif case["effect"] == "feature-loss":
        # Full blackout is explicitly unobservable; recovery is scored when
        # scene texture returns. These frames still enter the stabilizer.
        start, end = frames // 3, frames // 3 + 15
        if start <= index < end:
            image[:] = 127
            mask[:] = 0
            observable = False
    return image, target, mask, goal, injected, truth, segment, observable


def telemetry(result, index):
    """Stabilizer-reported events, saved beside (never used by) the pixel observer."""
    return {"reset": bool(result.reset and index), "accepted": bool(result.motion.accepted),
            "method": result.motion.method, "confidence": float(result.motion.confidence),
            "correction_fraction": float(result.correction_fraction),
            "risk_retention": float(result.risk_retention), "zoom": float(result.zoom),
            "rotation_intent": float(result.rotation_intent),
            "valid_ratio": float(result.valid_ratio)}


def run_case(config, case, seed, guard, protocol, output):
    size = tuple(protocol["resolution"])
    frames, fps = protocol["frames"], protocol["fps"]
    local_config = deepcopy(config)
    local_config.capture.fps = fps
    local_config.runtime.preview = False
    rng = np.random.default_rng(seed)
    scene_rng = np.random.default_rng(seed + 1000)
    pad = canvas_padding(case)
    scenes = [make_scene(size[0] * 2 + 2 * pad, size[1] * 2, scene_rng) for _ in range(2)]
    patch = make_scene(size[0] // 3, size[1] // 2, np.random.default_rng(seed + 2000))
    near = (make_scene(size[0] * 2 + 2 * near_padding(case), size[1] * 2,
                       np.random.default_rng(seed + 3000)) if case["effect"] == "parallax" else None)
    pipeline = StabilizationPipeline(local_config, foreground_guard=guard)
    observer = RenderedObserver(size)
    oracle_observer = RenderedObserver(size)
    oracle_scale = float(config.crop.min_zoom)
    oracle_zoom = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2), 0, oracle_scale)
    calibration_rows = []
    calibration_indices = calibration_frames(case, frames)
    use_landmarks = "max_landmark_residual_p95_px" in protocol["limits"]
    evidence = []
    digest = hashlib.sha256()
    output_digest = hashlib.sha256()
    method_seconds = 0.
    for index in range(frames):
        image, target, mask, goal, injected, truth, segment, observable = stimulus(
            scenes, patch, index, case, rng, size, fps, frames, near)
        digest.update(image.tobytes())
        cv2.setRNGSeed(seed + index)
        start = perf_counter()
        result = pipeline.process(image, 1. / fps)
        method_seconds += perf_counter() - start
        output_digest.update(result.frame.tobytes())
        cv2.setRNGSeed(100000 + seed + index)
        injected_matrix = camera_matrix(injected, size)
        target_to_raw = injected_matrix @ np.linalg.inv(truth) if use_landmarks else None
        row = observer.observe(target, image, result.frame, mask, truth, segment, target_to_raw)
        row.update(frame=index, segment=segment, observable=observable,
                   intended_pose=goal.tolist(), injected_pose=injected.tolist(),
                   stabilizer=telemetry(result, index))
        evidence.append(row)
        if index in calibration_indices:
            # A known ideal output checks that this fixture can be measured.
            # It never supplies data to the stabilizer or the output observer.
            zoom_matrix = np.vstack((oracle_zoom, [0., 0., 1.]))
            ideal_correction = zoom_matrix @ truth @ np.linalg.inv(injected_matrix)
            ideal_output = cv2.warpPerspective(image, ideal_correction, size)
            cv2.setRNGSeed(200000 + seed + index)
            calibration = oracle_observer.observe(target, image, ideal_output, mask, truth, segment,
                                                  target_to_raw)
            calibration.update(frame=index, segment=segment, observable=observable,
                               intended_pose=goal.tolist(), injected_pose=injected.tolist())
            calibration_rows.append(calibration)
    events = ([frames // 3 + 15] if case["effect"] == "feature-loss" else
              [frames // 2] if case["effect"] == "scene-cut" else [])
    limits = dict(protocol["limits"], resolution=list(size))
    metrics = summarize(evidence, protocol["warmup_frames"], case["shake"], events, limits)
    status, checks = assess(metrics, case["motion"], case["shake"], limits)
    calibration_metrics = summarize(calibration_rows, 0, False, [], limits)
    oracle_checks = {
        "registration": calibration_metrics["output_registration_fraction"] >= limits["min_registration_fraction"],
    }
    geometry_checks = ([
        ("landmark_residual_p95_px", False, "max_landmark_residual_p95_px"),
        ("landmark_support_p05", True, "min_landmark_support"),
    ] if use_landmarks else [("heldout_residual_p95_px", False, "max_heldout_residual_p95_px")])
    for name, minimum, limit in (*geometry_checks,
        ("match_coverage_p05", True, "min_match_coverage"),
        ("distortion_p05", True, "min_distortion"),
        ("aligned_psnr_p05_db", True, "min_aligned_psnr_db"),
        ("source_coverage_p05", True, "min_source_coverage"),
        ("comparison_area_p05", True, "min_comparison_area"),
        ("input_observer_translation_mae_px", False, "max_input_observer_error_px"),
    ):
        value = calibration_metrics[name]
        oracle_checks[name] = value is not None and (value >= limits[limit] if minimum else value <= limits[limit])
    checks["oracle_control_valid"] = all(oracle_checks.values())
    if not checks["oracle_control_valid"]:
        status = "measurement_invalid"
    result = {"case": case["id"], "seed": seed, "foreground_guard": guard,
              "status": status, "checks": checks, "metrics": metrics,
              "oracle_control_checks": oracle_checks,
              "oracle_control_metrics": calibration_metrics,
              "input_frames_sha256": digest.hexdigest(),
              "output_frames_sha256": output_digest.hexdigest(),
              "method_only_fps_desktop_diagnostic": frames / max(method_seconds, 1e-9)}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "per_frame.json", evidence)
    write_json(output / "oracle_frames.json", calibration_rows)
    write_json(output / "result.json", result)
    return result


def validate_protocol(protocol):
    if (protocol["frames"] < 30 or protocol["warmup_frames"] >= protocol["frames"] - 3
            or protocol["warmup_frames"] < 0 or protocol["fps"] <= 0):
        raise ValueError("Need at least 30 frames and an observable post-warmup interval")
    if len(protocol["resolution"]) != 2 or min(protocol["resolution"]) < 128:
        raise ValueError("Resolution must contain two dimensions of at least 128 pixels")
    if not protocol["seeds"] or set(protocol["guard_modes"]) != {False, True}:
        raise ValueError("Declare seeds and both foreground-guard modes")
    limits = protocol["limits"]
    if "max_landmark_residual_p95_px" in limits or "min_landmark_support" in limits:
        if not limits.get("max_landmark_residual_p95_px", 0) > 0 or not (
                0 < limits.get("min_landmark_support", 0) <= 1):
            raise ValueError("Declare a positive landmark-error limit and a support fraction in (0, 1]")
    identifiers = [case["id"] for case in protocol["cases"]]
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("Case identifiers must be unique")
    for case in protocol["cases"]:
        if (Path(case["id"]).name != case["id"] or case["id"] in {".", ".."}
                or case["motion"] not in {"stationary", "pan", "turn", "pan_burst"}
                or case["effect"] not in {"none", "foreground", "blur", "pan-blur", "parallax",
                                       "feature-loss", "scene-cut", "looming"}
                or type(case["shake"]) is not bool):
            raise ValueError(f"Invalid synthetic case: {case}")
        if case["motion"] == "turn" and protocol["frames"] / protocol["fps"] < 7:
            raise ValueError("Turn cases need at least seven seconds to include stops and overshoot")
        if case["effect"] in {"pan-blur", "parallax"} and case["motion"] != "pan_burst":
            raise ValueError("Pan blur and parallax are defined only for pan_burst motion")
        if case["effect"] == "parallax" and not (
                case.get("parallax_factor", 0) > 1 and 0 < case.get("near_fraction", 0) <= .5):
            raise ValueError("Parallax needs parallax_factor > 1 and near_fraction in (0, 0.5]")
        if case["motion"] == "pan_burst":
            speed, acceleration = case.get("speed_px_s", 0), case.get("accel_px_s2", 0)
            if not (speed > 0 and acceleration > 0 and 2 * speed / acceleration <= PAN_BURST_DURATION):
                raise ValueError(f"Pan burst needs positive speed/acceleration that fit {PAN_BURST_DURATION} s")
            if case["effect"] == "pan-blur" and not 0 < case.get("shutter_fraction", 0) <= 1:
                raise ValueError("Pan blur needs a shutter fraction in (0, 1]")
            if protocol["frames"] / protocol["fps"] < PAN_BURST_STARTS[1] + PAN_BURST_DURATION + 1:
                raise ValueError("Pan burst cases need a final stationary second to measure settling")


def run(args):
    if args.snapshot:
        verify(args.snapshot)
        source = args.snapshot / "source"
        if ROOT != source:
            limits = yaml.safe_load(args.protocol.read_bytes())["limits"]
            if ("max_landmark_residual_p95_px" in limits
                    and not (source / "configs" / "objective_landmarks.yaml").is_file()):
                raise ValueError("The frozen evaluator predates landmark geometry")
            command = [sys.executable, "-m", "jetson_stabilizer.benchmarking.benchmark_objective",
                       "--snapshot", str(args.snapshot), "--protocol", str(args.protocol),
                       "--output", str(args.output)]
            if args.check:
                command.append("--check")
            if args.case:
                for name in args.case:
                    command += ["--case", name]
            for value in args.override:
                command += ["--override", value]
            return subprocess.run(command, cwd=source,
                                  env=dict(os.environ, PYTHONPATH=str(source)), check=False).returncode
        args.config = args.snapshot / "effective_config.yaml"
    protocol_bytes = args.protocol.read_bytes()
    protocol = yaml.safe_load(protocol_bytes)
    validate_protocol(protocol)
    cases = protocol["cases"]
    if args.case:
        unknown = set(args.case) - {c["id"] for c in cases}
        if unknown:
            raise ValueError(f"Unknown cases: {sorted(unknown)}")
        cases = [c for c in cases if c["id"] in args.case]
    config = load_config(args.config)
    if args.override:
        apply_overrides(config, args.override)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.yaml").write_bytes(protocol_bytes)
    cv2.setNumThreads(config.runtime.cv_threads)
    implementation = {str(p.relative_to(ROOT)): sha(p)
                      for p in sorted((ROOT / "jetson_stabilizer").rglob("*.py"))}
    request = {"status": "running", "source_sha256": implementation,
               "protocol_sha256": sha(args.output / "protocol.yaml"),
               "effective_config": config_dict(config),
               "overrides": list(args.override),
               "snapshot": str(args.snapshot) if args.snapshot else None,
               "freeze_sha256": sha(args.snapshot / "freeze.json") if args.snapshot else None,
               "selected_cases": [c["id"] for c in cases],
               "partial_suite": len(cases) != len(protocol["cases"]),
               "environment": {"python": sys.version, "opencv": cv2.__version__, "numpy": np.__version__},
               "metric_definition": "Pixel-observed residual acceleration against known intended motion; "
                                    "not real-video independent_hf_reduction_percent",
               "scope": "Generated planar scenes; no real-video, perceptual-preference or Jetson timing claim"}
    write_json(args.output / "request.json", request)
    results = []
    try:
        for case in cases:
            for seed in protocol["seeds"]:
                for guard in protocol["guard_modes"]:
                    name = f"{case['id']}/seed-{seed}/guard-{'on' if guard else 'off'}"
                    print(f"Running {name}", flush=True)
                    result = run_case(config, case, seed, guard, protocol, args.output / name)
                    results.append(result)
                    write_json(args.output / "results.json", results)
                    print(f"  {result['status']}: " + ", ".join(k for k, v in result["checks"].items() if not v), flush=True)
        for case in cases:
            for seed in protocol["seeds"]:
                paired = [r for r in results if r["case"] == case["id"] and r["seed"] == seed]
                if len({r["input_frames_sha256"] for r in paired}) != 1:
                    raise ValueError("Guard modes did not receive identical generated inputs")
        passed = all(r["status"] == "pass" for r in results)
        write_json(args.output / "decision.json", {
            "numerical_contract_passed": passed, "runs": len(results),
            "passed": sum(r["status"] == "pass" for r in results),
            "failed": sum(r["status"] == "fail" for r in results),
            "measurement_invalid": sum(r["status"] == "measurement_invalid" for r in results),
            "partial_suite": request["partial_suite"],
            "promotion": "No deployment promotion from synthetic evidence alone"})
        lines = ["# Objective synthetic validation", "",
                 "Every score below is measured from rendered images against known scene references.",
                 "Missing registrations are counted; no internal correction or warp is supplied to the observer.",
                 "This residual-acceleration diagnostic is separate from the real-video HF metric.", "",
                 "| Case | Seed | Guard | Status | Accel. reduction % | Target error p95 px | Intent gain | Failed checks |",
                 "|---|---:|---|---|---:|---:|---:|---|"]
        format_value = lambda v: "n/a" if v is None else f"{v:.3f}"
        for r in results:
            m = r["metrics"]
            gain = m["pan_gain"] if m["pan_gain"] is not None else m["turn_gain"]
            lines.append(f"| {r['case']} | {r['seed']} | {'on' if r['foreground_guard'] else 'off'} | "
                         f"{r['status']} | {format_value(m['rendered_acceleration_reduction_percent'])} | "
                         f"{format_value(m['target_error_p95_px'])} | {format_value(gain)} | "
                         + ", ".join(k for k, v in r["checks"].items() if not v) + " |")
        lines += ["", "Thresholds were saved before execution in protocol.yaml. Failures do not trigger retuning.",
                  "Image similarity uses aligned common background only; retained content and support are checked separately.",
                  "Unobservable blackout frames are disclosed and excluded from image-based accuracy denominators; "
                  "they still enter the stabilizer. Recovery uses three consecutive observable registered frames "
                  "within the declared target error after texture returns or a cut."]
        if "max_landmark_residual_p95_px" in protocol["limits"]:
            lines += ["", "Local geometry uses held-out image tracks at known fixture locations with a "
                      "separate support gate. The legacy ORB residual is saved as a diagnostic."]
        (args.output / "report.md").write_text("\n".join(lines) + "\n")
        request["status"] = "complete"
        request["artifact_sha256"] = {
            str(p.relative_to(args.output)): sha(p) for p in sorted(args.output.rglob("*"))
            if p.is_file() and p.name != "request.json"}
        write_json(args.output / "request.json", request)
        print(f"Report: {args.output / 'report.md'}", flush=True)
        return 1 if args.check and not passed else 0
    except BaseException as exc:
        request.update(status="failed", error=str(exc) or type(exc).__name__)
        write_json(args.output / "request.json", request)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Run a named subset, clearly marked partial")
    parser.add_argument("--check", action="store_true", help="Exit nonzero if any declared check fails")
    parser.add_argument("--override", action="append", default=[],
                        help="Diagnostic section.key=value setting, recorded in request.json")
    args = parser.parse_args()
    if args.protocol is None:
        config_dir = (args.snapshot / "source" if args.snapshot else ROOT) / "configs"
        revised = config_dir / "objective_landmarks.yaml"
        args.protocol = revised if revised.is_file() else config_dir / "objective_validation.yaml"
    for name in ("config", "protocol", "snapshot", "output"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
