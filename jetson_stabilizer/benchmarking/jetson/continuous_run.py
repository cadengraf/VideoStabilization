"""Measure an uninterrupted frozen CLI run using its full per-frame log.

Live timestamps start after VideoCapture.read(), not at sensor exposure.
--smoke-file checks the harness on a desktop without making a camera claim.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
from time import monotonic, sleep

import numpy as np
import yaml

from jetson_stabilizer.benchmarking.research_cycle import sha, verify, write_json
from jetson_stabilizer.benchmarking.jetson.aggregate_jetson_results import parse_telemetry
from jetson_stabilizer.config import config_dict, load_config, validate_config


def summarize(rows: list[dict], fps: float, warmup: float,
              seconds: float | None = None) -> dict:
    if not rows:
        raise ValueError("No per-frame measurements")
    start = float(rows[0]["source_timestamp_s"])
    measured = [row for row in rows if float(row["source_timestamp_s"]) >= start + warmup
                and (seconds is None or float(row["source_timestamp_s"]) < start + warmup + seconds)]
    if len(measured) < 2:
        raise ValueError("Fewer than two frames after warmup")
    timestamps = np.array([float(r["source_timestamp_s"]) for r in measured])
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Source timestamps must be strictly increasing")
    latency = np.array([float(r["end_to_end_ms"]) for r in measured])
    compute = np.array([float(r["motion_ms"]) + float(r["warp_ms"]) for r in measured])
    period = 1000.0 / fps
    duration = float(timestamps[-1] - timestamps[0])
    return {
        "measured_frames": len(measured),
        "warmup_frames": sum(float(r["source_timestamp_s"]) < start + warmup for r in rows),
        "excluded_post_window_frames": sum(float(r["source_timestamp_s"]) >= start + warmup
                                           + seconds for r in rows) if seconds is not None else 0,
        "source_timestamp_span_seconds": duration,
        "processed_delivery_cadence_fps": (len(measured) - 1) / duration,
        "observed_capture_thread_skips": sum(int(r["dropped_since_previous"]) for r in measured),
        "delivery_to_output_ms": {f"p{q}": float(np.percentile(latency, q))
                                  for q in (50, 95, 99)},
        "method_compute_ms": {f"p{q}": float(np.percentile(compute, q)) for q in (50, 95, 99)},
        "target_period_ms": period,
        "software_delivery_budget_exceedances": int(np.count_nonzero(latency > period)),
        "software_delivery_budget_exceedance_fraction": float(np.mean(latency > period)),
        "state_resets": sum(int(r["state_reset"]) for r in measured),
        "minimum_internal_valid_ratio": min(float(r["valid_pixel_ratio"]) for r in measured),
        "boundary": "After capture.read() returns through method and writer.write() return; "
                    "includes application queue age, excludes exposure, camera/driver delay "
                    "and asynchronous encoder drain or display completion.",
        "drops_scope": "Skipped frames observed by the application capture thread; "
                       "upstream driver/sensor drops are unknown.",
    }


def first_timestamp(path: Path) -> float | None:
    if not path.is_file():
        return None
    with path.open(newline="") as handle:
        row = next(csv.DictReader(handle), None)
    try:
        return float(row["source_timestamp_s"]) if row else None
    except (ValueError, KeyError, TypeError):
        return None  # The child may still be writing its first buffered row.


def sampled_rss_mb(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except FileNotFoundError:
        pass
    return 0.0


def preflight() -> dict:
    return {"machine": platform.machine(),
            "jetson_release_present": Path("/etc/nv_tegra_release").is_file(),
            "video_devices": [str(p) for p in sorted(Path("/dev").glob("video*"))],
            "tegrastats": shutil.which("tegrastats")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", default="0")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--warmup-seconds", type=float, default=30)
    parser.add_argument("--encode", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke-file", type=Path)
    parser.add_argument("--smoke-frames", type=int, default=45)
    args = parser.parse_args()
    snapshot, output = args.snapshot.resolve(), args.output.resolve()
    verify(snapshot)
    hardware = preflight()
    if args.preflight:
        print(json.dumps(hardware, indent=2))
        return
    if args.seconds <= 0 or args.warmup_seconds < 0 or args.smoke_frames < 2:
        parser.error("Duration and frame counts must be positive; warmup must be nonnegative")
    smoke = args.smoke_file is not None
    if not smoke and (hardware["machine"] != "aarch64"
                      or not hardware["jetson_release_present"] or not hardware["tegrastats"]):
        parser.error("Live measurement requires a Jetson and tegrastats. "
                     "Use --smoke-file only to validate the harness on a desktop.")
    config = load_config(snapshot / "effective_config.yaml")
    config.capture.source = str(args.smoke_file.resolve()) if smoke else args.source
    config.capture.backend = "file" if smoke else args.backend
    if not smoke and (args.backend == "file" or Path(args.source).is_file()):
        parser.error("File inputs belong in --smoke-file and cannot establish live performance")
    config.runtime.preview = False
    config.runtime.side_by_side = False
    config.runtime.metrics_csv = str(output / "frames.csv")
    config.runtime.output = str(output / "output.mp4") if args.encode else ""
    config.runtime.max_frames = args.smoke_frames if smoke else 0
    validate_config(config)
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "effective_config.yaml"
    config_path.write_text(yaml.safe_dump(config_dict(config), sort_keys=False))
    source = snapshot / "source"
    command = [sys.executable, "-m", "jetson_stabilizer.cli", "--config", str(config_path)]
    request = {"status": "running", "hardware": hardware, "command": command,
               "snapshot": str(snapshot), "freeze_sha256": sha(snapshot / "freeze.json"),
               "harness_sha256": sha(Path(__file__)), "config_sha256": sha(config_path),
               "warmup_seconds": 0 if smoke else args.warmup_seconds,
               "requested_measurement_seconds": None if smoke else args.seconds,
               "scope": "desktop file smoke; no live timing claim" if smoke else "live Jetson camera",
               "encoding": args.encode}
    write_json(output / "request.json", request)
    process = telemetry = None
    stop_reason = "child_exit"
    peak_rss = 0.0
    error = None
    frames_path = output / "frames.csv"
    with (output / "run.log").open("w") as log, (output / "tegrastats.log").open("w") as power:
        try:
            process = subprocess.Popen(command, cwd=source,
                                       env=dict(os.environ, PYTHONPATH=str(source), PYTHONUNBUFFERED="1"),
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            launched = monotonic()
            first = None
            while process.poll() is None:
                peak_rss = max(peak_rss, sampled_rss_mb(process.pid))
                first = first if first is not None else first_timestamp(frames_path)
                if not smoke:
                    if first is not None and monotonic() >= first + args.warmup_seconds:
                        if telemetry is None:
                            telemetry = subprocess.Popen(
                                [hardware["tegrastats"], "--interval", "100"],
                                stdout=power, stderr=subprocess.STDOUT)
                    if first is not None and monotonic() >= first + args.warmup_seconds + args.seconds:
                        stop_reason = "measurement_timer"
                        os.killpg(process.pid, signal.SIGINT)
                        break
                    if first is None and monotonic() - launched > 30:
                        raise RuntimeError("No logged camera frames within 30 seconds")
                sleep(0.25)
            process.wait(timeout=15)
        except (Exception, KeyboardInterrupt) as exc:
            error = str(exc) or type(exc).__name__
        finally:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if telemetry is not None:
                telemetry.terminate()
                try:
                    telemetry.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    telemetry.kill()
                    telemetry.wait()
    request.update(stop_reason=stop_reason, error=error,
                   returncode=process.returncode if process is not None else None,
                   sampled_peak_process_rss_mb=peak_rss,
                   rss_scope="250 ms samples of CLI process; can miss transient peaks")
    try:
        with frames_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        summary = summarize(rows, config.capture.fps, request["warmup_seconds"],
                            None if smoke else args.seconds)
        watts, temps = parse_telemetry(output / "tegrastats.log")
        summary.update(mean_board_power_w=float(np.mean(watts)) if watts else None,
                       peak_sensor_temperature_c=max(temps) if temps else None,
                       power_samples=len(watts),
                       power_scope="Total board power during approximate measurement window; "
                                   "not idle-subtracted or isolated algorithm power")
        complete = process is not None and process.returncode == 0 and error is None
        if smoke:
            complete = complete and len(rows) == args.smoke_frames
        else:
            complete = complete and stop_reason == "measurement_timer" and bool(watts)
            complete = complete and summary["source_timestamp_span_seconds"] >= args.seconds - 1.0
        summary["status"] = "smoke_complete" if smoke and complete else "complete" if complete else "incomplete"
        summary["scope"] = request["scope"]
        if smoke:
            summary["boundary"] = "Unpaced file processing after decode; desktop harness check only"
        write_json(output / "summary.json", summary)
        request["status"] = summary["status"]
    except (OSError, ValueError, KeyError) as exc:
        request.update(status="failed", error=str(exc))
    request["artifact_sha256"] = {
        str(p.relative_to(output)): sha(p) for p in sorted(output.iterdir())
        if p.is_file() and p.name != "request.json"}
    write_json(output / "request.json", request)
    print(f"{request['status']}: {output}")
    if request["status"] not in {"complete", "smoke_complete"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
