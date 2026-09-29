"""Audit archived Jetson measurements without running an experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timing_summary(values: list[float], fps: float = 30.0) -> dict:
    if not values or not np.all(np.isfinite(values)) or min(values) < 0:
        raise ValueError("Expected nonempty, finite, nonnegative frame timings")
    times = np.asarray(values)
    return {
        "frames": len(values),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "max_ms": float(times.max()),
        "over_budget_frames": int(np.sum(times > 1000.0 / fps)),
        "over_budget_percent": float(100 * np.mean(times > 1000.0 / fps)),
    }


def audit(roots: list[Path], output: Path) -> None:
    sources: dict[str, str] = {}
    archives: dict[str, dict] = {}

    def record(path: Path) -> None:
        sources[str(path.resolve())] = digest(path)

    for root in roots:
        for summary in sorted(root.glob("**/paper-summary.csv")):
            run = summary.parent
            # Restrict discovery to systems results; never inspect held-out data.
            if not ((run / "runtime").is_dir() or (run / "system.txt").is_file()):
                continue
            files = sorted(
                p
                for p in run.rglob("*")
                if p.is_file() and p.suffix in {".csv", ".json", ".txt", ".log"}
            )
            identity = hashlib.sha256()
            for path in files:
                record(path)
                identity.update(str(path.relative_to(run)).encode())
                identity.update(sources[str(path.resolve())].encode())
            key = identity.hexdigest()
            if key in archives:
                archives[key]["copies"].append(str(run.resolve()))
                continue
            system = (
                (run / "system.txt").read_text()
                if (run / "system.txt").exists()
                else ""
            )
            with summary.open(newline="", encoding="utf-8") as handle:
                summary_rows = list(csv.DictReader(handle))
            item = {
                "path": str(run.resolve()),
                "copies": [],
                "archive_sha256": key,
                "system_metadata": system,
                "summary_rows": summary_rows,
                "timings": {},
                "soak": {},
            }
            for folder in sorted((run / "runtime").glob("*")):
                values = []
                repeats = []
                for path in sorted(folder.glob("run-*.csv")):
                    with path.open(newline="", encoding="utf-8") as handle:
                        rows = list(csv.DictReader(handle))
                    if not rows or "end_to_end_ms" not in rows[0]:
                        continue
                    times = [float(r["end_to_end_ms"]) for r in rows]
                    repeats.append({"file": str(path), **timing_summary(times)})
                    values.extend(times)
                if values:
                    item["timings"][folder.name] = {
                        "pooled": timing_summary(values),
                        "runs": repeats,
                    }
            soak_log = run / "soak" / "runs.log"
            if soak_log.exists():
                text = soak_log.read_text()
                rates = [
                    float(v)
                    for v in re.findall(r"Summary: \d+ frames, ([\d.]+) FPS", text)
                ]
                if rates:
                    item["soak"] = {
                        "completed_runs": len(rates),
                        "fps_min": min(rates),
                        "fps_median": float(np.median(rates)),
                        "fps_max": max(rates),
                        "runs_below_30_fps": sum(v < 30 for v in rates),
                        "first_10_mean_fps": float(np.mean(rates[:10])),
                        "last_10_mean_fps": float(np.mean(rates[-10:])),
                    }
                telemetry = run / "soak" / "tegrastats.log"
                if telemetry.exists():
                    temps = [
                        float(v)
                        for v in re.findall(r"@[\s]*([\d.]+)C", telemetry.read_text())
                    ]
                    if temps:
                        item["soak"]["peak_reported_sensor_c"] = max(temps)
            archives[key] = item

    output.mkdir(parents=True, exist_ok=True)
    result = {
        "roots": [str(p.resolve()) for p in roots],
        "archives": list(archives.values()),
        "source_sha256": sources,
        "timing_definition": "Recorded end_to_end_ms; file processing excludes read/decode in current instrumentation. Includes startup frames. Pooled tails are descriptive, not independent replicate inference.",
        "deadline_definition": "Recorded processing time > 1000/30 ms; not measured camera deadline misses.",
        "provenance_limit": "Archive hashes identify artifacts, not historical source code. Dirty commits require a source snapshot or patch for exact reproduction.",
    }
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# Archived Jetson evidence",
        "",
        result["timing_definition"],
        "",
        result["deadline_definition"],
        "",
        result["provenance_limit"],
        "",
        "| Archive | Profile | FPS | p95 / p99 recorded ms | Over 33.33 ms | RSS MB | Board W |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in archives.values():
        for row in item["summary_rows"]:
            timing = item["timings"].get(row["profile"], {}).get("pooled")
            tails = (
                f"{timing['p95_ms']:.2f} / {timing['p99_ms']:.2f}"
                if timing
                else "unavailable"
            )
            over = f"{timing['over_budget_percent']:.2f}%" if timing else "unavailable"
            lines.append(
                f"| {Path(item['path']).name} | {row['profile']} | {float(row['throughput_fps_mean']):.2f} | {tails} | {over} | {row.get('max_rss_mb', '')} | {row.get('mean_power_w', '')} |"
            )
    for item in archives.values():
        lines.extend(
            [
                "",
                f"Archive: {item['path']}",
                f"Identical copies: {item['copies']}",
                f"Soak: {json.dumps(item['soak'], sort_keys=True)}",
                "",
            ]
        )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print(
        f"Audited {len(archives)} unique archives; {len(sources)} source hashes. Report: {output / 'report.md'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("results/lightweight_audit")
    )
    args = parser.parse_args()
    for root in args.roots:
        if not root.is_dir():
            parser.error(f"Missing directory: {root}")
    audit(args.roots, args.output)


if __name__ == "__main__":
    main()
