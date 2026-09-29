"""Aggregate repeated Jetson benchmark runs into paper-ready tables."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


POWER_PATTERN = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)(?:mW)?/")
TEMPERATURE_PATTERN = re.compile(r"[A-Za-z0-9_]+@([0-9.]+)C")
RSS_PATTERN = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
OUTPUT_BACKEND_PATTERN = re.compile(r"^Output .+ via ([^\s]+)$", re.MULTILINE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    return parser.parse_args()


def parse_telemetry(path: Path) -> tuple[list[float], list[float]]:
    if not path.is_file():
        return [], []
    text = path.read_text(encoding="utf-8", errors="replace")
    power_w = [float(value) / 1000.0 for value in POWER_PATTERN.findall(text)]
    temperatures_c = [float(value) for value in TEMPERATURE_PATTERN.findall(text)]
    return power_w, temperatures_c


def parse_max_rss_mb(path: Path) -> float | None:
    if not path.is_file():
        return None
    match = RSS_PATTERN.search(path.read_text(encoding="utf-8", errors="replace"))
    return float(match.group(1)) / 1024.0 if match else None


def parse_output_backend(path: Path) -> str:
    if not path.is_file():
        return ""
    match = OUTPUT_BACKEND_PATTERN.search(
        path.read_text(encoding="utf-8", errors="replace")
    )
    return match.group(1) if match else ""


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def standard_deviation(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(value: float | None, digits: int = 2) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def load_runs(result_dir: Path) -> list[dict[str, object]]:
    runs: list[dict[str, object]] = []
    runtime_dir = result_dir / "runtime"
    for summary_path in sorted(runtime_dir.glob("*/run-*.json")):
        profile = summary_path.parent.name
        run_id = summary_path.stem.removeprefix("run-")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        power, temperatures = parse_telemetry(
            summary_path.with_name(f"run-{run_id}-tegrastats.log")
        )
        max_rss = parse_max_rss_mb(summary_path.with_name(f"run-{run_id}-time.txt"))
        runs.append(
            {
                "profile": profile,
                "run": int(run_id),
                "resolution": "x".join(str(value) for value in summary.get("resolution", [])),
                "execution_mode": "encoded" if profile.endswith("-encoded") else "algorithm",
                "output_backend": parse_output_backend(
                    summary_path.with_name(f"run-{run_id}.log")
                ),
                "frames": summary["frames"],
                "throughput_fps": summary["throughput_fps"],
                "acceptance_percent": 100.0 * summary["acceptance_fraction"],
                "phase_fallback_percent": 100.0 * summary["phase_fallback_fraction"],
                "compute_mean_ms": summary["timing_ms"]["compute_mean"],
                "compute_p95_ms": summary["timing_ms"]["compute_p95"],
                "motion_p95_ms": summary["timing_ms"]["motion_p95"],
                "warp_p95_ms": summary["timing_ms"]["warp_p95"],
                "mean_zoom": summary["crop"]["mean_zoom"],
                "minimum_valid_pixel_ratio": summary["crop"]["minimum_valid_pixel_ratio"],
                "risk_activation_percent": 100.0
                * summary.get("risk", {}).get("activation_fraction", 0.0),
                "mean_power_w": mean(power),
                "peak_temperature_c": max(temperatures) if temperatures else None,
                "max_rss_mb": max_rss,
            }
        )
    return runs


def aggregate(
    runs: list[dict[str, object]], idle_power_w: float | None = None
) -> list[dict[str, object]]:
    profiles = sorted({str(run["profile"]) for run in runs})
    rows: list[dict[str, object]] = []
    for profile in profiles:
        selected = [run for run in runs if run["profile"] == profile]

        def values(key: str) -> list[float]:
            return [float(run[key]) for run in selected if run[key] is not None]

        throughput = values("throughput_fps")
        temperatures = values("peak_temperature_c")
        rss = values("max_rss_mb")
        throughput_mean = mean(throughput)
        power_mean = mean(values("mean_power_w"))
        incremental_power = (
            max(0.0, power_mean - idle_power_w)
            if power_mean is not None and idle_power_w is not None
            else None
        )
        rows.append(
            {
                "profile": profile,
                "resolution": selected[0].get("resolution", ""),
                "execution_mode": selected[0].get("execution_mode", "algorithm"),
                "output_backend": selected[0].get("output_backend", ""),
                "runs": len(selected),
                "throughput_fps_mean": throughput_mean,
                "throughput_fps_sd": standard_deviation(throughput),
                "compute_mean_ms": mean(values("compute_mean_ms")),
                "compute_p95_ms": mean(values("compute_p95_ms")),
                "acceptance_percent": mean(values("acceptance_percent")),
                "mean_zoom": mean(values("mean_zoom")),
                "minimum_valid_pixel_ratio": min(values("minimum_valid_pixel_ratio")),
                "risk_activation_percent": mean(values("risk_activation_percent")),
                "mean_power_w": power_mean,
                "idle_power_w": idle_power_w,
                "incremental_power_w": incremental_power,
                "board_energy_j_per_frame": (
                    power_mean / throughput_mean
                    if power_mean is not None and throughput_mean
                    else None
                ),
                "incremental_energy_j_per_frame": (
                    incremental_power / throughput_mean
                    if incremental_power is not None and throughput_mean
                    else None
                ),
                "peak_temperature_c": max(temperatures) if temperatures else None,
                "max_rss_mb": max(rss) if rss else None,
            }
        )
    def sort_key(row: dict[str, object]) -> tuple[int, int]:
        resolution = str(row.get("resolution", "0x0"))
        try:
            width = int(resolution.split("x", 1)[0])
        except ValueError:
            width = 0
        mode = 1 if row.get("execution_mode") == "encoded" else 0
        return width, mode

    return sorted(rows, key=sort_key)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "| Profile | Resolution | Path | Runs | FPS (mean ± SD) | Compute mean/p95 (ms) | Risk active | Accepted | Zoom | Valid pixels | Power total/incremental (W) | Energy incremental (J/frame) | Peak temp (°C) | Max RSS (MB) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {profile} | {resolution} | {mode} | {runs} | {fps} ± {fps_sd} | {compute}/{compute_p95} | "
            "{risk_active}% | {accepted}% | {zoom}× | {valid}% | {power}/{incremental_power} | {energy} | {temperature} | {rss} |".format(
                profile=row["profile"],
                resolution=row["resolution"],
                mode=(
                    f"{row['execution_mode']} ({row['output_backend']})"
                    if row["output_backend"]
                    else row["execution_mode"]
                ),
                runs=row["runs"],
                fps=fmt(row["throughput_fps_mean"]),
                fps_sd=fmt(row["throughput_fps_sd"]),
                compute=fmt(row["compute_mean_ms"]),
                compute_p95=fmt(row["compute_p95_ms"]),
                risk_active=fmt(row["risk_activation_percent"], 1),
                accepted=fmt(row["acceptance_percent"], 1),
                zoom=fmt(row["mean_zoom"], 3),
                valid=fmt(
                    None if row["minimum_valid_pixel_ratio"] is None
                    else 100.0 * float(row["minimum_valid_pixel_ratio"]),
                    1,
                ),
                power=fmt(row["mean_power_w"]),
                incremental_power=fmt(row["incremental_power_w"]),
                energy=fmt(row["incremental_energy_j_per_frame"], 4),
                temperature=fmt(row["peak_temperature_c"], 1),
                rss=fmt(row["max_rss_mb"], 1),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the compact systems table consumed by the manuscript."""
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Resolution & Path & FPS mean$\pm$SD & p95 (ms) & Power (W) & mJ/frame & Peak $^\circ$C \\",
        r"\midrule",
    ]
    for row in rows:
        mode = str(row["execution_mode"])
        if row.get("output_backend"):
            mode += f" ({row['output_backend']})"
        mode = mode.replace("_", r"\_")
        energy = row.get("incremental_energy_j_per_frame")
        energy_mj = None if energy is None else 1000.0 * float(energy)
        lines.append(
            "{resolution} & {mode} & {fps}$\\pm${fps_sd} & {p95} & {power} & {energy} & {temperature} \\\\".format(
                resolution=str(row["resolution"]).replace("x", r"$\times$"),
                mode=mode,
                fps=fmt(row.get("throughput_fps_mean")),
                fps_sd=fmt(row.get("throughput_fps_sd")),
                p95=fmt(row.get("compute_p95_ms")),
                power=fmt(row.get("mean_power_w")),
                energy=fmt(energy_mj, 1),
                temperature=fmt(row.get("peak_temperature_c"), 1),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    runs = load_runs(result_dir)
    if not runs:
        raise SystemExit(f"No runtime summaries found under {result_dir / 'runtime'}")
    idle_power, _ = parse_telemetry(result_dir / "idle-tegrastats.log")
    summary = aggregate(runs, mean(idle_power))
    write_csv(result_dir / "paper-runs.csv", runs)
    write_csv(result_dir / "paper-summary.csv", summary)
    write_markdown(result_dir / "paper-summary.md", summary)
    write_latex(result_dir / "paper-summary.tex", summary)
    (result_dir / "paper-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print((result_dir / "paper-summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
