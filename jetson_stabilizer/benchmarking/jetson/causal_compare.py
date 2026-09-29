"""Matched single-pass systems comparison using one FFmpeg output pipeline."""

from __future__ import annotations
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
import cv2
from jetson_stabilizer.benchmarking.jetson.provenance import verify, sha, write_json
from jetson_stabilizer.benchmarking.jetson.frozen_jetson import clock_check
from jetson_stabilizer.benchmarking.jetson.causal_worker import FILTER, METHODS, worker
from jetson_stabilizer.benchmarking.jetson.aggregate_jetson_results import parse_telemetry


def tree_rss(root):
    """Sample the sum of resident pages of a process and descendants (shared pages double counted)."""
    total = 0
    pending = [root]
    while pending:
        pid = pending.pop()
        try:
            fields = Path(f"/proc/{pid}/statm").read_text().split()
            total += int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
            pending.extend(
                int(p)
                for p in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
            )
        except (OSError, ValueError, IndexError):
            pass
    return total / (1024 * 1024)


def trial(args, clip, method, mode, directory, limit=0):
    directory.mkdir(parents=True, exist_ok=False)
    output = directory / "output.mp4"
    cmd = [
        sys.executable,
        "-m",
        "jetson_stabilizer.benchmarking.jetson.causal_compare",
        "worker",
        "--bundle",
        str(args.bundle),
        "--input",
        str(clip),
        "--method",
        method,
        "--mode",
        mode,
        "--output",
        str(output),
        "--limit",
        str(limit),
    ]
    with (
        (directory / "power.log").open("w") as power,
        (directory / "process.log").open("w") as log,
    ):
        telemetry = (
            subprocess.Popen(
                ["tegrastats", "--interval", "1000"],
                stdout=power,
                stderr=subprocess.STDOUT,
            )
            if not args.smoke
            else None
        )
        begin = time.perf_counter()
        peak = 0
        process = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=args.bundle / "source"
        )
        try:
            while process.poll() is None:
                peak = max(peak, tree_rss(process.pid))
                time.sleep(0.02)
            elapsed = time.perf_counter() - begin
            if process.returncode:
                raise RuntimeError(f"Trial failed; see {directory}/process.log")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
            if telemetry is not None:
                telemetry.terminate()
                telemetry.wait(timeout=10)
    record = json.loads(output.with_suffix(".json").read_text())
    watts, temps = parse_telemetry(directory / "power.log")
    require_power_samples(watts, smoke=args.smoke, warmup=limit > 0)
    record.update(
        method=method,
        mode=mode,
        wall_seconds=elapsed,
        wall_fps=record["frames"] / elapsed,
        sampled_process_tree_rss_mb=peak,
        mean_board_w=sum(watts) / len(watts) if watts else None,
        peak_temperature_c=max(temps) if temps else None,
    )
    write_json(directory / "result.json", record)
    return record


def require_power_samples(watts, *, smoke, warmup):
    # Warmups establish execution readiness, not reported power measurements.
    # Fast controls may finish before tegrastats emits its first sample.
    if not smoke and not warmup and not watts:
        raise RuntimeError("No power samples in measured trial; inspect power.log")


def run(args):
    verify(args.bundle)
    if Path(__file__).resolve().parents[3] != args.bundle / "source":
        raise RuntimeError(
            "Run from the prepared bundle/source directory to avoid package shadowing"
        )
    for p in [args.regular, args.quick_rotation]:
        if not p.is_file():
            raise RuntimeError(f"Missing input: {p}")
    if not args.smoke:
        if (
            platform.machine() != "aarch64"
            or not Path("/etc/nv_tegra_release").exists()
        ):
            raise RuntimeError("Jetson required")
        clock_check(args.clocks)
        if not shutil.which("tegrastats"):
            raise RuntimeError("tegrastats required")
    help_text = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "filter=deshake"],
        stderr=subprocess.STDOUT,
        text=True,
    )
    if "blocksize" not in help_text:
        raise RuntimeError("FFmpeg deshake unavailable")
    destination = args.bundle / ("smoke" if args.smoke else "causal-measurements")
    destination.mkdir(exist_ok=False)
    state = {
        "status": "running",
        "smoke_only": args.smoke,
        "freeze_sha256": sha(args.bundle / "freeze.json"),
        "inputs": {str(p): sha(p) for p in [args.regular, args.quick_rotation]},
        "category_hashes": {
            "Regular": sha(args.regular),
            "QuickRotation": sha(args.quick_rotation),
        },
        "filter": FILTER,
        "repeats": args.repeats,
        "ffmpeg_help": help_text,
        "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True),
        "ffmpeg_sha256": sha(Path(shutil.which("ffmpeg"))),
        "opencv_build": cv2.getBuildInformation(),
        "boundary": "Whole worker wall time: initialization, OpenCV decode, method, common BGR-to-YUV420 conversion, FFmpeg output and drain. No per-frame deadline claim.",
        "rss": "20 ms sampled sum of process-tree RSS; shared pages may be counted twice; samples may miss brief peaks.",
    }
    write_json(destination / "run.json", state)
    if not args.smoke:
        shutil.copy2(args.clocks, destination / "clocks.txt")
    try:
        if not args.smoke:
            with (destination / "idle-power.log").open("w") as log:
                idle = subprocess.Popen(
                    ["tegrastats", "--interval", "1000"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    time.sleep(60)
                finally:
                    idle.terminate()
                    idle.wait(timeout=10)
        records = []
        for category, clip in [
            ("Regular", args.regular),
            ("QuickRotation", args.quick_rotation),
        ]:
            for mode in ["no-encode", "encoded"]:
                for method in METHODS:
                    trial(
                        args,
                        clip,
                        method,
                        mode,
                        destination / category / mode / f"warmup-{method}",
                        limit=60,
                    )
                for repeat in range(args.repeats):
                    order = METHODS[repeat % 3 :] + METHODS[: repeat % 3]
                    if repeat % 2:
                        order = order[::-1]
                    for method in order:
                        print(category, mode, repeat + 1, method, flush=True)
                        r = trial(
                            args,
                            clip,
                            method,
                            mode,
                            destination / category / mode / f"{method}-{repeat+1}",
                        )
                        records.append(dict(category=category, repeat=repeat + 1, **r))
        verify(args.bundle)
        state.update(status="complete", records=records)
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        state["artifact_sha256"] = {
            str(p.relative_to(destination)): sha(p)
            for p in destination.rglob("*")
            if p.is_file() and p.name != "run.json"
        }
        write_json(destination / "run.json", state)
    print("Complete:", destination, flush=True)


def analyze(args):
    verify(args.bundle)
    root = args.bundle / "causal-measurements"
    state = json.loads((root / "run.json").read_text())
    if (
        state["status"] != "complete"
        or state["smoke_only"]
        or state["freeze_sha256"] != sha(args.bundle / "freeze.json")
    ):
        raise RuntimeError("Need a completed, unchanged hardware run")
    for name, h in state["artifact_sha256"].items():
        if sha(root / name) != h:
            raise RuntimeError(f"Changed artifact: {name}")
    out = args.bundle / "causal-analysis"
    out.mkdir(exist_ok=False)
    import statistics

    lines = [
        "# Matched causal systems comparison",
        "",
        state["boundary"],
        "",
        state["rss"],
        "",
        "| Clip | Method | Path | Wall FPS mean +/- SD | Sampled RSS max MB | Board W mean |",
        "|---|---|---|---:|---:|---:|",
    ]
    for cat in ["Regular", "QuickRotation"]:
        for mode in ["no-encode", "encoded"]:
            for method in METHODS:
                rs = [
                    r
                    for r in state["records"]
                    if r["category"] == cat
                    and r["mode"] == mode
                    and r["method"] == method
                ]
                rates = [r["wall_fps"] for r in rs]
                lines.append(
                    f"| {cat} | {method} | {mode} | {statistics.mean(rates):.2f} +/- {statistics.stdev(rates) if len(rates)>1 else 0:.2f} | {max(r['sampled_process_tree_rss_mb'] for r in rs):.1f} | {statistics.mean(r['mean_board_w'] for r in rs):.2f} |"
                )
    (out / "systems.md").write_text("\n".join(lines) + "\n")
    # Input paths may refer to the Jetson: caller supplies the copied original workloads.
    for method in METHODS:
        manifest = out / f"{method}.csv"
        with manifest.open("w") as handle:
            w = csv.DictWriter(
                handle,
                fieldnames=["id", "input", "output", "category", "split", "method"],
            )
            w.writeheader()
            for cat, clip in [
                ("Regular", args.regular),
                ("QuickRotation", args.quick_rotation),
            ]:
                if sha(clip) != state["category_hashes"][cat]:
                    raise RuntimeError("Analysis input hash mismatch")
                w.writerow(
                    dict(
                        id=cat,
                        input=str(clip),
                        output=str(root / cat / "encoded" / f"{method}-1/output.mp4"),
                        category=cat,
                        split="development",
                        method=method,
                    )
                )
        with (out / f"{method}.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jetson_stabilizer.benchmarking.paper.paper_metrics",
                    str(manifest),
                    "--output-dir",
                    str(out / method),
                    "--method",
                    method,
                    "--workers",
                    "1",
                    "--fail-fast",
                ],
                cwd=args.bundle / "source",
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    print("Analysis:", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="stage", required=True)
    w = s.add_parser("worker")
    w.add_argument("--input", type=Path, required=True)
    w.add_argument("--method", choices=METHODS, required=True)
    w.add_argument("--mode", choices=["no-encode", "encoded"], required=True)
    w.add_argument("--output", type=Path, required=True)
    w.add_argument("--limit", type=int, default=0)
    a_parser = s.add_parser("analyze")
    a_parser.add_argument("--bundle", type=Path, required=True)
    a_parser.add_argument("--regular", type=Path, required=True)
    a_parser.add_argument("--quick-rotation", type=Path, required=True)
    r = s.add_parser("run")
    r.add_argument("--regular", type=Path, required=True)
    r.add_argument("--quick-rotation", type=Path, required=True)
    r.add_argument("--clocks", type=Path)
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--smoke", action="store_true")
    for q in (w, r):
        q.add_argument("--bundle", type=Path, required=True)
    a = p.parse_args()
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.expanduser().resolve())
    if a.stage == "run":
        if a.repeats < 1 or (not a.smoke and a.clocks is None):
            p.error("Positive repeats and clock proof required")
        run(a)
    elif a.stage == "analyze":
        analyze(a)
    else:
        worker(a)


if __name__ == "__main__":
    main()
