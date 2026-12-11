"""Attribute known-motion output spikes to motion phases and stabilizer events.

Reads completed ``benchmark_objective`` outputs that share one protocol. Every
arm must have received byte-identical generated inputs. Accelerations are the
observer's pixel-measured output pose minus the known intended pose, using the
same contiguous-registration rule as ``synthetic_render_metrics.summarize``.
Stabilizer telemetry is used only to label frames, never to measure them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from jetson_stabilizer.benchmarking.research_cycle import sha, write_json

EVENTS = {
    "reset": lambda t: t["reset"],
    "rejected_motion": lambda t: not t["accepted"],
    "crop_fraction_below_095": lambda t: t["correction_fraction"] < .95,
    "risk_retention_below_095": lambda t: t["risk_retention"] < .95,
}
PHASES = ("rest", "ramp", "cruise", "settle")


def residual_accelerations(rows, warmup, edge_scale):
    """Per-frame |second difference of (output - intended)| and the raw equivalent."""
    eligible = {r["frame"] for r in rows if r["frame"] >= warmup and r["observable"]}
    samples = {}
    window = []
    for row in rows:
        usable = row["frame"] in eligible and row["raw_registered"] and row["output_registered"]
        if not usable or (window and (window[-1]["frame"] + 1 != row["frame"]
                                      or window[-1]["segment"] != row["segment"])):
            window = []
        if not usable:
            continue
        window = (window + [row])[-3:]
        if len(window) == 3:
            values = {}
            for arm in ("output", "raw"):
                error = [np.asarray(r[f"{arm}_pose"]) - r["intended_pose"] for r in window]
                acceleration = error[2] - 2 * error[1] + error[0]
                acceleration[2] *= edge_scale
                values[arm] = float(np.linalg.norm(acceleration))
            samples[row["frame"]] = values
    return samples


def phase_labels(rows, fps):
    """Label each frame from the known intended path only."""
    x = np.array([r["intended_pose"][0] for r in rows])
    velocity = np.r_[0., np.diff(x)] * fps
    acceleration = np.r_[0., np.diff(velocity)] * fps
    moving = np.abs(velocity) > 1e-6
    labels, last_motion = [], -10 ** 9
    for index in range(len(rows)):
        # A second difference at frame i spans frames i-2..i.
        span = slice(max(index - 2, 0), index + 1)
        if np.any(np.abs(acceleration[span]) > 1e-6):
            label = "ramp"
        elif np.any(moving[span]):
            label = "cruise"
        elif index - last_motion <= fps:
            label = "settle"
        else:
            label = "rest"
        if moving[index]:
            last_motion = index
        labels.append(label)
    return labels


def rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None


def analyze_run(directory, protocol):
    rows = json.loads((directory / "per_frame.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    fps, warmup = protocol["fps"], protocol["warmup_frames"]
    edge_scale = np.hypot(*protocol["resolution"]) * .5
    samples = residual_accelerations(rows, warmup, edge_scale)
    labels = phase_labels(rows, fps)
    by_frame = {r["frame"]: r for r in rows}
    frames = sorted(samples)
    output = np.array([samples[f]["output"] for f in frames])
    raw = np.array([samples[f]["raw"] for f in frames])
    cutoff = float(np.percentile(output, 95))
    top = [f for f, value in zip(frames, output) if value >= cutoff]
    flags = {f: {name: any(rule(by_frame[i]["stabilizer"]) for i in range(f - 2, f + 1))
                 for name, rule in EVENTS.items()} for f in frames}
    events = {name: {"all": float(np.mean([flags[f][name] for f in frames])),
                     "top": float(np.mean([flags[f][name] for f in top]))} for name in EVENTS}
    phases = {}
    for phase in PHASES:
        chosen = [i for i, f in enumerate(frames) if labels[f] == phase]
        target = [by_frame[f]["output_target_error_px"] for f in frames
                  if labels[f] == phase and "output_target_error_px" in by_frame[f]]
        phases[phase] = {
            "samples": len(chosen), "top_share": float(np.mean([labels[f] == phase for f in top])),
            "output_accel_rms_px": rms(output[chosen]), "raw_accel_rms_px": rms(raw[chosen]),
            "target_error_p95_px": float(np.percentile(target, 95)) if target else None}
    telemetry = [r["stabilizer"] for r in rows if r["frame"] >= warmup]
    metrics = result["metrics"]
    return {
        "case": result["case"], "seed": result["seed"], "guard": result["foreground_guard"],
        "status": result["status"], "failed_checks": [k for k, v in result["checks"].items() if not v],
        "input_frames_sha256": result["input_frames_sha256"],
        "acceleration_reduction_percent": metrics["rendered_acceleration_reduction_percent"],
        "output_accel_rms_px": rms(output), "output_accel_p95_px": cutoff,
        "raw_accel_rms_px": rms(raw), "target_error_p95_px": metrics["target_error_p95_px"],
        "pan_gain": metrics["pan_gain"], "retained_source_area_p05": metrics["retained_source_area_p05"],
        "source_coverage_p05": metrics["source_coverage_p05"],
        "resets": int(sum(t["reset"] for t in telemetry)),
        "rejected": int(sum(not t["accepted"] for t in telemetry)),
        "crop_fraction_min": float(min(t["correction_fraction"] for t in telemetry)),
        "crop_fraction_below_095_share": float(np.mean([t["correction_fraction"] < .95 for t in telemetry])),
        "risk_retention_min": float(min(t["risk_retention"] for t in telemetry)),
        "phases": phases, "events": events,
    }


def analyze(arms: dict[str, Path], output: Path):
    protocol_bytes = {name: (path / "protocol.yaml").read_bytes() for name, path in arms.items()}
    if len(set(protocol_bytes.values())) != 1:
        raise ValueError("All arms must use the same protocol bytes")
    protocol = yaml.safe_load(next(iter(protocol_bytes.values())))
    requests = {name: json.loads((path / "request.json").read_text()) for name, path in arms.items()}
    for name, request in requests.items():
        if request["status"] != "complete" or request["partial_suite"]:
            raise ValueError(f"{name} is not a complete run")
    runs = {name: {} for name in arms}
    for name, path in arms.items():
        for result_path in sorted(path.glob("*/seed-*/guard-*/result.json")):
            record = analyze_run(result_path.parent, protocol)
            runs[name][record["case"], record["seed"], record["guard"]] = record
    keys = sorted(next(iter(runs.values())))
    for name, records in runs.items():
        if sorted(records) != keys:
            raise ValueError(f"{name} does not contain the same runs")
        for key in keys:
            if records[key]["input_frames_sha256"] != runs[next(iter(runs))][key]["input_frames_sha256"]:
                raise ValueError(f"Arms received different inputs for {key}")
    reference = next(iter(arms))
    cases = sorted({key[0] for key in keys}, key=lambda c: [x["id"] for x in protocol["cases"]].index(c))
    lines = ["# Fast-pan attribution", "",
             "Generated planar scenes with known intended motion. All arms received byte-identical inputs. "
             "Accelerations are pixel-observed output pose minus intended pose (edge-equivalent pixels). "
             "Stabilizer telemetry labels frames; it never supplies a measurement.", "",
             f"Reference arm: `{reference}`. Overrides: " +
             "; ".join(f"`{n}`: {requests[n]['overrides'] or 'none'}" for n in arms), "",
             "## Arms (mean over seeds and guard modes)", "",
             "| Case | Arm | Pass | Accel. reduction % | Output accel RMS px | p95 px | "
             "Target error p95 px | Pan gain | Resets | Crop <0.95 share | Source coverage p05 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    mean = lambda values: float(np.mean([v for v in values if v is not None])) \
        if any(v is not None for v in values) else float("nan")
    summary = {"protocol_sha256": sha(next(iter(arms.values())) / "protocol.yaml"),
               "arms": {n: str(p) for n, p in arms.items()},
               "overrides": {n: requests[n]["overrides"] for n in arms}, "cases": {}}
    for case in cases:
        summary["cases"][case] = {}
        for name in arms:
            records = [runs[name][k] for k in keys if k[0] == case]
            row = {field: mean([r[field] for r in records]) for field in (
                "acceleration_reduction_percent", "output_accel_rms_px", "output_accel_p95_px",
                "target_error_p95_px", "pan_gain", "resets", "crop_fraction_below_095_share",
                "source_coverage_p05")}
            row["passed"] = sum(r["status"] == "pass" for r in records)
            row["runs"] = len(records)
            row["failed_checks"] = sorted({c for r in records for c in r["failed_checks"]})
            row["phases"] = {phase: {field: mean([r["phases"][phase][field] for r in records])
                                     for field in ("output_accel_rms_px", "raw_accel_rms_px",
                                                   "top_share", "target_error_p95_px")}
                             for phase in PHASES}
            row["events"] = {event: {part: mean([r["events"][event][part] for r in records])
                                     for part in ("all", "top")} for event in EVENTS}
            summary["cases"][case][name] = row
            lines.append(
                f"| {case} | {name} | {row['passed']}/{row['runs']} | "
                f"{row['acceleration_reduction_percent']:.1f} | {row['output_accel_rms_px']:.2f} | "
                f"{row['output_accel_p95_px']:.2f} | {row['target_error_p95_px']:.1f} | "
                f"{row['pan_gain']:.3f} | {row['resets']:.1f} | "
                f"{row['crop_fraction_below_095_share']:.2f} | {row['source_coverage_p05']:.3f} |")
    lines += ["", "## Where the reference arm's residual acceleration occurs", "",
              "Phases come from the known intended path: `ramp` windows include a pan start or stop, "
              "`cruise` is constant-speed panning, `settle` is the first second after a pan.", "",
              "| Case | Phase | Raw accel RMS px | Output accel RMS px | Share of top-5% spikes | "
              "Target error p95 px |", "|---|---|---:|---:|---:|---:|"]
    for case in cases:
        for phase, values in summary["cases"][case][reference]["phases"].items():
            lines.append(f"| {case} | {phase} | {values['raw_accel_rms_px']:.2f} | "
                         f"{values['output_accel_rms_px']:.2f} | {values['top_share']:.0%} | "
                         f"{values['target_error_p95_px']:.1f} |")
    lines += ["", "## Event overlap in the reference arm", "",
              "Share of acceleration windows (three frames) containing each telemetry event.", "",
              "| Case | Event | All windows | Top-5% spike windows |", "|---|---|---:|---:|"]
    for case in cases:
        for event, values in summary["cases"][case][reference]["events"].items():
            lines.append(f"| {case} | {event} | {values['all']:.1%} | {values['top']:.1%} |")
    lines += ["", "## Paired change from the reference arm", "",
              "Same generated inputs; mean over seeds and guard modes. Negative acceleration change is less shake.", "",
              "| Case | Arm | Output accel RMS change px | p95 change px | Target error p95 change px |",
              "|---|---|---:|---:|---:|"]
    for case in cases:
        for name in arms:
            if name == reference:
                continue
            deltas = [(runs[name][k]["output_accel_rms_px"] - runs[reference][k]["output_accel_rms_px"],
                       runs[name][k]["output_accel_p95_px"] - runs[reference][k]["output_accel_p95_px"],
                       runs[name][k]["target_error_p95_px"] - runs[reference][k]["target_error_p95_px"])
                      for k in keys if k[0] == case]
            change = np.mean(deltas, axis=0)
            lines.append(f"| {case} | {name} | {change[0]:+.2f} | {change[1]:+.2f} | {change[2]:+.1f} |")
    lines += ["", "Ablation arms are diagnostic interventions, not deployment candidates. "
              "Two seeds and two guard modes per case; planar synthetic scenes only."]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "runs.json", {name: list(records.values()) for name, records in runs.items()})
    write_json(output / "summary.json", summary)
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print((output / "report.md").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", nargs=2, metavar=("NAME", "DIR"), required=True,
                        help="First arm is the reference")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze({name: Path(path).resolve() for name, path in args.arm}, args.output.resolve())


if __name__ == "__main__":
    main()
