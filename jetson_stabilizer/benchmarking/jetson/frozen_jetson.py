"""Prepare and run an isolated legacy-controller systems comparison."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from jetson_stabilizer.benchmarking.jetson.provenance import sha, verify, write_json

import cv2
import yaml

from jetson_stabilizer.config import config_dict, load_config
from jetson_stabilizer.benchmarking.jetson.aggregate_jetson_results import (
    parse_telemetry,
    parse_max_rss_mb,
)
from jetson_stabilizer.benchmarking.paper.run_vidstab_baseline import require_vidstab

ROOT = Path(__file__).resolve().parents[3]


def prepare(destination: Path) -> None:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    source = destination / "source"
    source.mkdir()
    # Explicit source allowlist: no datasets, credentials, results, or .git files.
    for folder in ("jetson_stabilizer", "configs"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".sh", ".yaml"}:
                target = source / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    for name in ("pyproject.toml",):
        shutil.copy2(ROOT / name, source / name)
    selected = config_dict(load_config(ROOT / "configs/hardware/jetson_risk_aware.yaml"))
    selected["smoothing"]["intent_coherence_enabled"] = False
    selected["hybrid"]["enabled"] = False
    selected["foreground"]["enabled"] = False
    selected["risk"]["enabled"] = True
    selected["runtime"].update(
        preview=False, output="", metrics_csv="", output_backend="auto"
    )
    profiles = source / "frozen_profiles"
    profiles.mkdir()
    for label, enabled in (("selected", True), ("risk-off", False)):
        selected["risk"]["enabled"] = enabled
        (profiles / f"{label}.yaml").write_text(
            yaml.safe_dump(selected, sort_keys=False)
        )
    hashes = {
        str(p.relative_to(source)): sha(p)
        for p in sorted(source.rglob("*"))
        if p.is_file()
    }
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    write_json(
        destination / "freeze.json",
        {
            "schema": 1,
            "commit_context": commit.stdout.strip(),
            "source_sha256": hashes,
            "claim": "New legacy-controller systems experiment; no promotion or held-out gate pass implied.",
            "variants": ["selected", "risk-off", "libvidstab-offline"],
            "foreground_guard": False,
            "coherence": False,
            "hybrid": False,
        },
    )
    print(f"Prepared {destination}. Transfer this entire directory to Jetson.")


def command(arguments: list[str], log: Path, cwd: Path) -> None:
    print("Running:", " ".join(map(str, arguments)), flush=True)
    with log.open("w") as handle:
        subprocess.run(
            arguments, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, check=True
        )


def clock_check(path: Path) -> None:
    text = path.read_text()
    cpu_pairs = re.findall(
        r"^cpu\d+:?[^\n]*?MinFreq=(\d+)\s+MaxFreq=(\d+)", text, re.MULTILINE
    )
    gpu_pairs = re.findall(r"^GPU\s+MinFreq=(\d+)\s+MaxFreq=(\d+)", text, re.MULTILINE)
    pairs = cpu_pairs + gpu_pairs
    if (
        "Machine:NVIDIA Jetson" not in text
        or not cpu_pairs
        or not gpu_pairs
        or any(a != b for a, b in pairs)
    ):
        raise SystemExit(
            "Clock proof must show a Jetson with equal CPU/GPU min/max frequencies."
        )


def run(args: argparse.Namespace) -> None:
    bundle = args.bundle.resolve()
    verify(bundle)
    source = bundle / "source"
    if ROOT != source:
        # Execute the copied implementation, never an editable-installed checkout.
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(source)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "jetson_stabilizer.benchmarking.jetson.frozen_jetson",
                "run",
                "--bundle",
                str(bundle),
                "--regular",
                str(args.regular),
                "--quick-rotation",
                str(args.quick_rotation),
                "--clocks",
                str(args.clocks),
                "--repeats",
                str(args.repeats),
                "--soak-minutes",
                str(args.soak_minutes),
            ],
            cwd=source,
            env=environment,
            check=True,
        )
        return
    if platform.machine() != "aarch64" or not Path("/etc/nv_tegra_release").exists():
        raise SystemExit(
            "Run this experiment on the Jetson; preparation and tests work on desktop."
        )
    if not shutil.which("tegrastats"):
        raise SystemExit("tegrastats is required for matched power measurements.")
    ffmpeg = require_vidstab()
    clock_check(args.clocks)
    for clip in (args.regular, args.quick_rotation):
        if not clip.is_file():
            raise SystemExit(f"Missing development clip: {clip}")
    results = bundle / "measurements"
    results.mkdir(exist_ok=False)
    shutil.copy2(args.clocks, results / "jetson-clocks-show.txt")
    write_json(
        results / "run.json",
        {
            "status": "running",
            "freeze_sha256": sha(bundle / "freeze.json"),
            "results_root": str(results),
            "inputs": {str(p): sha(p) for p in (args.regular, args.quick_rotation)},
            "repeats": args.repeats,
            "soak_minutes": args.soak_minutes,
            "python": sys.version,
            "opencv": cv2.__version__,
            "opencv_build": cv2.getBuildInformation(),
            "ffmpeg": subprocess.check_output([ffmpeg, "-version"], text=True),
            "scope": "Two development clips; controlled 720p upscale; not corpus quality or live-camera latency.",
        },
    )
    command(
        [sys.executable, "-m", "pip", "freeze"], results / "dependencies.txt", source
    )
    all_rows = []
    for category, clip in (
        ("Regular", args.regular),
        ("QuickRotation", args.quick_rotation),
    ):
        out = results / category
        env = os.environ.copy()
        env.update(
            PYTHON_BIN=sys.executable,
            RESULT_DIR=str(out),
            REPEATS=str(args.repeats),
            MAX_FRAMES="0",
            SOAK_MINUTES="0",
            WORKLOAD_LABELS="720p",
            EXECUTION_MODES="algorithm encoded",
            IDLE_SECONDS="60",
            CLOCKS_PROOF=str(args.clocks),
            KEEP_OUTPUTS="1",
            PROFILE_CONFIGS=f"selected={source}/frozen_profiles/selected.yaml risk-off={source}/frozen_profiles/risk-off.yaml",
        )
        # The existing shell format is whitespace-delimited; reject ambiguity.
        if any(c.isspace() for c in str(source)):
            raise SystemExit("Place the bundle in a path without whitespace.")
        subprocess.run(
            [
                "bash",
                str(
                    source
                    / "jetson_stabilizer/benchmarking/jetson/run_multires_system_benchmark.sh"
                ),
                str(clip),
            ],
            cwd=source,
            env=env,
            check=True,
        )
        for telemetry_path in out.glob("runtime/*/run-*-tegrastats.log"):
            if not parse_telemetry(telemetry_path)[0]:
                raise SystemExit(f"Missing power samples: {telemetry_path}")
        workload = out / "workloads/720p.mp4"
        # Both passes and software encoding are charged to the offline reference.
        manifest = out / "external-input.csv"
        with manifest.open("w") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["id", "input", "category", "split"]
            )
            writer.writeheader()
            writer.writerow(
                dict(
                    id=category,
                    input=str(workload),
                    category=category,
                    split="development",
                )
            )
        external = out / "libvidstab-offline"
        external.mkdir()
        external_rows = []
        for repeat in range(1, args.repeats + 1):
            trial = external / f"run-{repeat}"
            telemetry_path = external / f"run-{repeat}-tegrastats.log"
            with telemetry_path.open("w") as telemetry:
                sampler = subprocess.Popen(
                    ["tegrastats", "--interval", "1000"],
                    stdout=telemetry,
                    stderr=subprocess.STDOUT,
                )
                started = time.perf_counter()
                try:
                    command(
                        [
                            sys.executable,
                            "-m",
                            "jetson_stabilizer.benchmarking.jetson.measure_process",
                            "--output",
                            str(external / f"run-{repeat}-time.txt"),
                            "--",
                            sys.executable,
                            "-m",
                            "jetson_stabilizer.benchmarking.paper.run_vidstab_baseline",
                            str(manifest),
                            "--output-dir",
                            str(trial),
                        ],
                        external / f"run-{repeat}.log",
                        source,
                    )
                finally:
                    elapsed = time.perf_counter() - started
                    sampler.terminate()
                    sampler.wait(timeout=10)
            power, temps = parse_telemetry(telemetry_path)
            capture = cv2.VideoCapture(str(trial / f"videos/{category}.mp4"))
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            if not frames or not power:
                raise SystemExit(
                    "External trial has no output frames or power samples."
                )
            external_rows.append(
                dict(
                    run=repeat,
                    wall_seconds=elapsed,
                    frames=frames,
                    two_pass_wall_fps=frames / elapsed,
                    mean_board_w=sum(power) / len(power),
                    peak_temperature_c=max(temps) if temps else None,
                    max_rss_mb=parse_max_rss_mb(external / f"run-{repeat}-time.txt"),
                )
            )
        write_json(
            external / "summary.json",
            {
                "causal": False,
                "passes": 2,
                "runs": external_rows,
                "boundary": "Whole Python/FFmpeg process wall time, including both passes and startup. No per-frame deadline claim.",
                "encoding": "FFmpeg MPEG4 q=3; internal variants use OpenCV MP4V. Same resolution, different encoder settings; not an isolated algorithm efficiency comparison.",
                "order": "External runs follow internal paired trials; cross-method order is not randomized.",
            },
        )
        for method in ("selected", "risk-off"):
            all_rows.append(
                dict(
                    id=category,
                    input=str(workload),
                    output=str(out / f"runtime/{method}-720p-encoded/run-1.mp4"),
                    category=category,
                    split="development",
                    method=method,
                )
            )
        all_rows.append(
            dict(
                id=category,
                input=str(workload),
                output=str(external / f"run-1/videos/{category}.mp4"),
                category=category,
                split="development",
                method="libvidstab-offline",
            )
        )
        all_rows.append(
            dict(
                id=category,
                input=str(workload),
                output=str(workload),
                category=category,
                split="development",
                method="identity",
            )
        )
        expected_capture = cv2.VideoCapture(str(workload))
        expected_frames = int(expected_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        expected_capture.release()
        for row in (r for r in all_rows if r["category"] == category):
            rendered = cv2.VideoCapture(row["output"])
            actual_frames = int(rendered.get(cv2.CAP_PROP_FRAME_COUNT))
            rendered.release()
            if expected_frames <= 0 or actual_frames != expected_frames:
                raise SystemExit(f"Output frame count mismatch: {row['output']}")
    if args.soak_minutes:
        env.update(
            RESULT_DIR=str(results / "soak-selected"),
            REPEATS="1",
            PROFILE_CONFIGS=f"selected={source}/frozen_profiles/selected.yaml",
            CONFIG=str(source / "frozen_profiles/selected.yaml"),
            PROFILE_LABEL="selected",
            SOAK_MINUTES=str(args.soak_minutes),
            EXECUTION_MODES="encoded",
        )
        subprocess.run(
            [
                "bash",
                str(
                    source
                    / "jetson_stabilizer/benchmarking/jetson/run_multires_system_benchmark.sh"
                ),
                str(args.regular),
            ],
            cwd=source,
            env=env,
            check=True,
        )
    with (results / "quality-manifest.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    verify(bundle)
    metadata = json.loads((results / "run.json").read_text())
    metadata["status"] = "complete"
    metadata["artifact_sha256"] = {
        str(p.relative_to(results)): sha(p)
        for p in sorted(results.rglob("*"))
        if p.is_file() and p != results / "run.json"
    }
    write_json(results / "run.json", metadata)
    print(
        f"Complete: {results}. Copy the bundle back to desktop for output quality evaluation."
    )


def analyze(bundle: Path) -> None:
    verify(bundle)
    results = bundle / "measurements"
    metadata = json.loads((results / "run.json").read_text())
    if metadata["status"] != "complete" or metadata["freeze_sha256"] != sha(
        bundle / "freeze.json"
    ):
        raise SystemExit("Incomplete run or changed freeze manifest.")
    for name, expected in metadata["artifact_sha256"].items():
        if sha(results / name) != expected:
            raise SystemExit(f"Changed result artifact: {name}")
    analysis = bundle / "analysis"
    analysis.mkdir(exist_ok=False)
    with (results / "quality-manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    old = Path(metadata["results_root"])
    for row in rows:
        for key in ("input", "output"):
            row[key] = str(results / Path(row[key]).relative_to(old))
    for method in sorted({row["method"] for row in rows}):
        manifest = analysis / f"{method}.csv"
        with manifest.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(row for row in rows if row["method"] == method)
        command(
            [
                sys.executable,
                "-m",
                "jetson_stabilizer.benchmarking.paper.paper_metrics",
                str(manifest),
                "--output-dir",
                str(analysis / method),
                "--workers",
                "1",
                "--method",
                method,
                "--fail-fast",
            ],
            analysis / f"{method}.log",
            bundle / "source",
        )
    command(
        [
            sys.executable,
            "-m",
            "jetson_stabilizer.benchmarking.jetson.audit_lightweight",
            str(results),
            "--output",
            str(analysis / "timing"),
        ],
        analysis / "timing.log",
        bundle / "source",
    )
    print(f"Quality and timing reports: {analysis}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    preparation = sub.add_parser("prepare")
    preparation.add_argument("--bundle", type=Path, required=True)
    evaluation = sub.add_parser("analyze")
    evaluation.add_argument("--bundle", type=Path, required=True)
    execution = sub.add_parser("run")
    execution.add_argument("--bundle", type=Path, required=True)
    execution.add_argument("--regular", type=Path, required=True)
    execution.add_argument("--quick-rotation", type=Path, required=True)
    execution.add_argument("--clocks", type=Path, required=True)
    execution.add_argument("--repeats", type=int, default=5)
    execution.add_argument("--soak-minutes", type=int, default=30)
    args = parser.parse_args()
    args.bundle = args.bundle.expanduser().resolve()
    if args.stage == "prepare":
        prepare(args.bundle)
    elif args.stage == "analyze":
        analyze(args.bundle)
    else:
        if args.repeats < 1 or args.soak_minutes < 0:
            parser.error("repeats must be positive; soak minutes must be nonnegative")
        for field in ("regular", "quick_rotation", "clocks"):
            setattr(args, field, getattr(args, field).expanduser().resolve())
        run(args)


if __name__ == "__main__":
    main()
