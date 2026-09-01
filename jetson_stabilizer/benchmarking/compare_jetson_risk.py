"""Compare paired same-workload Jetson runs with risk disabled and enabled."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> int:
    args = parse_args()
    root = args.result_dir.resolve()
    rows = read_rows(root / "paper-runs.csv")
    records: list[dict[str, object]] = []
    for mode in ("algorithm", "encoded"):
        disabled = {
            int(row["run"]): row
            for row in rows
            if row["profile"] == f"risk-off-720p-{mode}"
        }
        enabled = {
            int(row["run"]): row
            for row in rows
            if row["profile"] == f"risk-on-720p-{mode}"
        }
        common = sorted(set(disabled) & set(enabled))
        if len(common) < 5:
            raise SystemExit(
                f"Expected five paired {mode} runs, found {len(common)}."
            )
        off_fps = [float(disabled[index]["throughput_fps"]) for index in common]
        on_fps = [float(enabled[index]["throughput_fps"]) for index in common]
        off_p95 = [float(disabled[index]["compute_p95_ms"]) for index in common]
        on_p95 = [float(enabled[index]["compute_p95_ms"]) for index in common]
        paired_fps = [on - off for on, off in zip(on_fps, off_fps)]
        paired_p95 = [on - off for on, off in zip(on_p95, off_p95)]
        activation = mean(
            [float(enabled[index]["risk_activation_percent"]) for index in common]
        )
        off_activation = mean(
            [float(disabled[index]["risk_activation_percent"]) for index in common]
        )
        if off_activation != 0.0 or activation <= 0.0:
            raise SystemExit(
                f"Invalid controller activation for {mode}: "
                f"off={off_activation:.3f}%, on={activation:.3f}%."
            )
        records.append(
            {
                "path": mode,
                "paired_runs": len(common),
                "risk_off_fps_mean": mean(off_fps),
                "risk_off_fps_sd": sd(off_fps),
                "risk_on_fps_mean": mean(on_fps),
                "risk_on_fps_sd": sd(on_fps),
                "fps_delta_mean": mean(paired_fps),
                "fps_delta_sd": sd(paired_fps),
                "fps_delta_percent": 100.0 * mean(paired_fps) / mean(off_fps),
                "risk_off_p95_ms": mean(off_p95),
                "risk_on_p95_ms": mean(on_p95),
                "p95_delta_ms": mean(paired_p95),
                "p95_delta_sd_ms": sd(paired_p95),
                "risk_activation_percent": activation,
            }
        )

    markdown = [
        "| Path | Paired runs | Risk off FPS | Risk on FPS | FPS delta | p95 off/on (ms) | p95 delta (ms) | Risk active |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    latex = [
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Path & FPS off & FPS on & $\Delta$FPS & p95 off/on & Active \\",
        r"\midrule",
    ]
    for row in records:
        markdown.append(
            f"| {row['path']} | {row['paired_runs']} | "
            f"{row['risk_off_fps_mean']:.2f} ± {row['risk_off_fps_sd']:.2f} | "
            f"{row['risk_on_fps_mean']:.2f} ± {row['risk_on_fps_sd']:.2f} | "
            f"{row['fps_delta_percent']:+.2f}% | "
            f"{row['risk_off_p95_ms']:.2f}/{row['risk_on_p95_ms']:.2f} | "
            f"{row['p95_delta_ms']:+.2f} ± {row['p95_delta_sd_ms']:.2f} | "
            f"{row['risk_activation_percent']:.1f}% |"
        )
        latex.append(
            f"{row['path']} & {row['risk_off_fps_mean']:.2f}\\(\\pm\\){row['risk_off_fps_sd']:.2f} & "
            f"{row['risk_on_fps_mean']:.2f}\\(\\pm\\){row['risk_on_fps_sd']:.2f} & "
            f"{row['fps_delta_percent']:+.2f}\\% & "
            f"{row['risk_off_p95_ms']:.2f}/{row['risk_on_p95_ms']:.2f} & "
            f"{row['risk_activation_percent']:.1f}\\% \\\\"
        )
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    (root / "risk-comparison.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    (root / "risk-comparison.tex").write_text(
        "\n".join(latex) + "\n", encoding="utf-8"
    )
    (root / "risk-comparison.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    print("\n".join(markdown), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
