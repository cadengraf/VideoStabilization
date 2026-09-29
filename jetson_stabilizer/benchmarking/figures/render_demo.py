"""Render an inspectable stabilization demo from a prerecorded video file."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from jetson_stabilizer.config import load_config
from jetson_stabilizer.causal_global_stabilization.transform_geometry import centered_params
from jetson_stabilizer.causal_global_stabilization.pipeline import StabilizationPipeline


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "jetson_nano.yaml"

METRIC_FIELDS = (
    "frame",
    "timestamp_s",
    "motion_method",
    "motion_accepted",
    "confidence",
    "tracks",
    "classical_tracks",
    "learned_tracks",
    "learned_used",
    "inliers",
    "inlier_ratio",
    "spatial_coverage",
    "reprojection_error",
    "correction_x",
    "correction_y",
    "correction_angle_deg",
    "rotation_intent",
    "correction_fraction",
    "risk_active",
    "risk_score",
    "risk_retention",
    "zoom",
    "valid_pixel_ratio",
    "motion_ms",
    "feature_detection_ms",
    "feature_tracking_ms",
    "model_fit_ms",
    "tracking_model_ms",
    "learned_extraction_ms",
    "learned_matching_ms",
    "phase_ms",
    "warp_ms",
    "processing_ms",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stabilize a prerecorded video and save full-resolution, side-by-side, "
            "contact-sheet, metric, and summary outputs. This command never opens a camera."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="prerecorded video file")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("results/outputs/demo"))
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes the full file")
    parser.add_argument("--view-width", type=int, default=640, help="width of each comparison panel")
    parser.add_argument("--contact-frames", type=int, default=6)
    return parser.parse_args()


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video writer: {path}")
    return writer


def annotate(frame: np.ndarray, title: str, detail: str = "") -> np.ndarray:
    result = frame.copy()
    overlay = result.copy()
    cv2.rectangle(overlay, (0, 0), (result.shape[1], 58), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.62, result, 0.38, 0.0, result)
    cv2.putText(
        result, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
        (255, 255, 255), 2, cv2.LINE_AA,
    )
    if detail:
        cv2.putText(
            result, detail, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.47,
            (150, 230, 255), 1, cv2.LINE_AA,
        )
    return result


def comparison_frame(
    raw: np.ndarray,
    stabilized: np.ndarray,
    result,
    panel_width: int,
) -> np.ndarray:
    scale = min(1.0, panel_width / raw.shape[1])
    size = (
        max(2, round(raw.shape[1] * scale) // 2 * 2),
        max(2, round(raw.shape[0] * scale) // 2 * 2),
    )
    if size != (raw.shape[1], raw.shape[0]):
        raw = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
        stabilized = cv2.resize(stabilized, size, interpolation=cv2.INTER_AREA)
    left = annotate(raw, "INPUT")
    detail = (
        f"zoom {result.zoom:.3f}x | {result.motion.method} | "
        f"confidence {result.motion.confidence:.2f} | turn {result.rotation_intent:.2f} | "
        f"crop {result.correction_fraction:.2f} | "
        f"risk {result.risk_retention:.2f}"
    )
    right = annotate(stabilized, "JETSONSTAB", detail)
    divider = np.full((size[1], 4, 3), 235, dtype=np.uint8)
    return np.hstack((left, divider, right))


def write_contact_sheet(samples: list[tuple[int, np.ndarray]], path: Path) -> None:
    if not samples:
        return
    columns = 2
    gap = 12
    rows = (len(samples) + columns - 1) // columns
    cell_height, cell_width = samples[0][1].shape[:2]
    sheet = np.full(
        (rows * cell_height + (rows + 1) * gap,
         columns * cell_width + (columns + 1) * gap, 3),
        28,
        dtype=np.uint8,
    )
    for index, (frame_index, frame) in enumerate(samples):
        row, column = divmod(index, columns)
        x = gap + column * (cell_width + gap)
        y = gap + row * (cell_height + gap)
        sample = frame.copy()
        cv2.putText(
            sample, f"frame {frame_index}", (14, sample.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
        sheet[y : y + cell_height, x : x + cell_width] = sample
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"Could not write contact sheet: {path}")


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input must be an existing regular video file: {input_path}")
    if args.max_frames < 0 or args.view_width < 160 or args.contact_frames < 1:
        raise SystemExit("Use max-frames >= 0, view-width >= 160, and contact-frames >= 1")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stabilized_path = output_dir / "stabilized.mp4"
    comparison_path = output_dir / "comparison.mp4"
    contact_path = output_dir / "contact-sheet.jpg"
    metrics_path = output_dir / "metrics.csv"
    summary_path = output_dir / "summary.json"

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise SystemExit(f"OpenCV could not open input video: {input_path}")
    width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps = source_fps if np.isfinite(source_fps) and source_fps > 0 else 30.0
    reported_frames = max(0, round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    effective_frames = reported_frames
    if args.max_frames:
        effective_frames = min(reported_frames, args.max_frames) if reported_frames else args.max_frames
    sample_targets = set(
        int(value)
        for value in np.linspace(0, max(0, effective_frames - 1), args.contact_frames)
    ) if effective_frames else {0}

    config = load_config(args.config)
    config.capture.fps = fps
    config.runtime.preview = False
    stabilizer = StabilizationPipeline(config, foreground_guard=False)

    if width % 2 or height % 2:
        raise SystemExit(
            f"Input dimensions must be even for reliable MP4 export: {width}x{height}"
        )
    stabilized_writer = open_writer(stabilized_path, fps, (width, height))
    view_scale = min(1.0, args.view_width / width)
    view_size = (
        max(2, round(width * view_scale) // 2 * 2),
        max(2, round(height * view_scale) // 2 * 2),
    )
    comparison_writer = open_writer(
        comparison_path, fps, (view_size[0] * 2 + 4, view_size[1])
    )

    samples: list[tuple[int, np.ndarray]] = []
    accepted = 0
    estimates = 0
    zooms: list[float] = []
    valid_ratios: list[float] = []
    motion_times: list[float] = []
    detection_times: list[float] = []
    tracking_times: list[float] = []
    model_fit_times: list[float] = []
    tracking_model_times: list[float] = []
    learned_extraction_times: list[float] = []
    learned_matching_times: list[float] = []
    learned_used: list[bool] = []
    phase_times: list[float] = []
    warp_times: list[float] = []
    processing_times: list[float] = []
    risk_active: list[bool] = []
    risk_scores: list[float] = []
    risk_retentions: list[float] = []
    frame_index = 0
    run_start = perf_counter()
    metrics_file = metrics_path.open("w", newline="", encoding="utf-8")
    metrics_writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
    metrics_writer.writeheader()
    try:
        while args.max_frames == 0 or frame_index < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            process_start = perf_counter()
            result = stabilizer.process(frame, 1.0 / fps)
            processing_ms = (perf_counter() - process_start) * 1000.0
            comparison = comparison_frame(frame, result.frame, result, args.view_width)
            stabilized_writer.write(result.frame)
            comparison_writer.write(comparison)

            if frame_index in sample_targets or (not reported_frames and len(samples) < args.contact_frames):
                samples.append((frame_index, comparison.copy()))
            if result.motion.method != "initial":
                estimates += 1
                accepted += int(result.motion.accepted)
            correction = centered_params(result.correction, (width, height))
            metrics_writer.writerow(
                {
                    "frame": frame_index,
                    "timestamp_s": frame_index / fps,
                    "motion_method": result.motion.method,
                    "motion_accepted": int(result.motion.accepted),
                    "confidence": result.motion.confidence,
                    "tracks": result.motion.tracks,
                    "classical_tracks": result.motion.classical_tracks,
                    "learned_tracks": result.motion.learned_tracks,
                    "learned_used": int(result.motion.learned_used),
                    "inliers": result.motion.inliers,
                    "inlier_ratio": result.motion.inlier_ratio,
                    "spatial_coverage": result.motion.coverage,
                    "reprojection_error": result.motion.reprojection_error,
                    "correction_x": correction[0],
                    "correction_y": correction[1],
                    "correction_angle_deg": np.degrees(correction[2]),
                    "rotation_intent": result.rotation_intent,
                    "correction_fraction": result.correction_fraction,
                    "risk_active": int(result.risk_active),
                    "risk_score": result.risk_score,
                    "risk_retention": result.risk_retention,
                    "zoom": result.zoom,
                    "valid_pixel_ratio": result.valid_ratio,
                    "motion_ms": result.motion_ms,
                    "feature_detection_ms": result.motion.feature_detection_ms,
                    "feature_tracking_ms": result.motion.feature_tracking_ms,
                    "model_fit_ms": result.motion.model_fit_ms,
                    "tracking_model_ms": result.motion.tracking_model_ms,
                    "learned_extraction_ms": result.motion.learned_extraction_ms,
                    "learned_matching_ms": result.motion.learned_matching_ms,
                    "phase_ms": result.motion.phase_ms,
                    "warp_ms": result.warp_ms,
                    "processing_ms": processing_ms,
                }
            )
            zooms.append(result.zoom)
            valid_ratios.append(result.valid_ratio)
            motion_times.append(result.motion_ms)
            detection_times.append(result.motion.feature_detection_ms)
            tracking_times.append(result.motion.feature_tracking_ms)
            model_fit_times.append(result.motion.model_fit_ms)
            tracking_model_times.append(result.motion.tracking_model_ms)
            learned_extraction_times.append(result.motion.learned_extraction_ms)
            learned_matching_times.append(result.motion.learned_matching_ms)
            learned_used.append(result.motion.learned_used)
            phase_times.append(result.motion.phase_ms)
            warp_times.append(result.warp_ms)
            processing_times.append(processing_ms)
            risk_active.append(result.risk_active)
            risk_scores.append(result.risk_score)
            risk_retentions.append(result.risk_retention)
            frame_index += 1
            if frame_index % 100 == 0:
                print(f"Rendered {frame_index} frames...", flush=True)
    finally:
        capture.release()
        stabilized_writer.release()
        comparison_writer.release()
        metrics_file.close()

    if frame_index == 0:
        raise SystemExit(f"No decodable frames found in: {input_path}")
    elapsed = perf_counter() - run_start
    write_contact_sheet(samples, contact_path)
    summary = {
        "input": str(input_path),
        "config": str(args.config.expanduser().resolve()),
        "source": {"width": width, "height": height, "fps": fps, "reported_frames": reported_frames},
        "run": {
            "frames": frame_index,
            "elapsed_seconds": elapsed,
            "processing_fps": frame_index / max(elapsed, 1e-9),
            "accepted_percent": 100.0 * accepted / max(estimates, 1),
            "mean_zoom": float(np.mean(zooms)),
            "max_zoom": max(zooms),
            "minimum_valid_pixel_ratio": min(valid_ratios),
            "processing_ms_p50": percentile(processing_times, 50),
            "processing_ms_p95": percentile(processing_times, 95),
            "motion_ms_p50": percentile(motion_times, 50),
            "motion_ms_p95": percentile(motion_times, 95),
            "feature_detection_ms_p50": percentile(detection_times, 50),
            "feature_detection_ms_p95": percentile(detection_times, 95),
            "feature_tracking_ms_p50": percentile(tracking_times, 50),
            "feature_tracking_ms_p95": percentile(tracking_times, 95),
            "model_fit_ms_p50": percentile(model_fit_times, 50),
            "model_fit_ms_p95": percentile(model_fit_times, 95),
            "tracking_model_ms_p50": percentile(tracking_model_times, 50),
            "tracking_model_ms_p95": percentile(tracking_model_times, 95),
            "learned_extraction_ms_p50": percentile(learned_extraction_times, 50),
            "learned_extraction_ms_p95": percentile(learned_extraction_times, 95),
            "learned_matching_ms_p50": percentile(learned_matching_times, 50),
            "learned_matching_ms_p95": percentile(learned_matching_times, 95),
            "learned_use_percent": 100.0 * float(np.mean(learned_used)),
            "phase_ms_p50": percentile(phase_times, 50),
            "phase_ms_p95": percentile(phase_times, 95),
            "warp_ms_p50": percentile(warp_times, 50),
            "warp_ms_p95": percentile(warp_times, 95),
            "risk_activation_percent": 100.0 * float(np.mean(risk_active)),
            "risk_score_p95": percentile(risk_scores, 95),
            "risk_retention_p05": percentile(risk_retentions, 5),
        },
        "outputs": {
            "stabilized_video": str(stabilized_path),
            "comparison_video": str(comparison_path),
            "contact_sheet": str(contact_path),
            "frame_metrics": str(metrics_path),
        },
        "note": "Video-only export; source audio is not copied.",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["run"], indent=2))
    print(f"View: {comparison_path}")
    print(f"Contact sheet: {contact_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
