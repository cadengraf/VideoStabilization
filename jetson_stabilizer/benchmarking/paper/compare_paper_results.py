#!/usr/bin/env python3
"""Create paired statistical comparisons and paper-ready metric tables."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


METRICS = {
    "stability_score": ("LF path ratio", 1),
    "independent_hf_reduction_percent": ("HF reduction (\\%)", 1),
    "fov_ratio_mean": ("FOV ratio", 1),
    "distortion_score_min": ("Distortion", 1),
    "tile_correlation_mean": ("Correlation", 1),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result", action="append", required=True, metavar="METHOD=CSV",
        help="method label and jetson_stabilizer.benchmarking.paper.paper_metrics per_video.csv (repeatable)",
    )
    parser.add_argument("--baseline", default="identity")
    parser.add_argument(
        "--category",
        action="append",
        default=[],
        help="restrict every method to this category (repeatable)",
    )
    parser.add_argument("--output-dir", default="results/paper-comparison")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def load_result(
    specification: str, categories: tuple[str, ...] = ()
) -> tuple[str, dict[str, dict]]:
    if "=" not in specification:
        raise ValueError(f"expected METHOD=CSV, got {specification!r}")
    method, filename = specification.split("=", 1)
    with Path(filename).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    usable = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        if categories and row.get("category") not in categories:
            continue
        usable[row["id"]] = row
    if not usable:
        raise ValueError(f"{filename} contains no successful rows")
    return method, usable


def finite(row: dict, metric: str):
    try:
        value = float(row[metric])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def bootstrap_mean_ci(values, rng, samples):
    values = np.asarray(values, dtype=np.float64)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return np.percentile(draws, [2.5, 97.5])


def paired_randomization_p(differences, rng, samples):
    differences = np.asarray(differences, dtype=np.float64)
    observed = abs(float(np.mean(differences)))
    if len(differences) <= 20:
        signs = np.asarray(
            list(itertools.product((-1.0, 1.0), repeat=len(differences)))
        )
    else:
        signs = rng.choice((-1.0, 1.0), size=(samples, len(differences)))
    null = np.abs(np.mean(signs * differences, axis=1))
    return float((np.count_nonzero(null >= observed) + 1) / (len(null) + 1))


def holm_adjust(records):
    order = sorted(range(len(records)), key=lambda index: records[index]["p_value"])
    running = 0.0
    count = len(records)
    for rank, index in enumerate(order):
        adjusted = min(1.0, records[index]["p_value"] * (count - rank))
        running = max(running, adjusted)
        records[index]["p_holm"] = running


def markdown_table(summary, methods):
    lines = [
        "| Method | LF path ratio ↑ | HF reduction ↑ | FOV ↑ | Distortion ↑ | Correlation ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    keys = list(METRICS)
    for method in methods:
        cells = [method]
        for key in keys:
            record = next(
                (row for row in summary if row["method"] == method and row["category"] == "ALL" and row["metric"] == key),
                None,
            )
            cells.append(f"{record['mean']:.3f}" if record else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def latex_table(summary, methods):
    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & LF ratio $\uparrow$ & HF red. $\uparrow$ & FOV $\uparrow$ & Dist. $\uparrow$ & Corr. $\uparrow$ \\",
        r"\midrule",
    ]
    for method in methods:
        values = []
        for key in METRICS:
            record = next(
                (row for row in summary if row["method"] == method and row["category"] == "ALL" and row["metric"] == key),
                None,
            )
            values.append(f"{record['mean']:.3f}" if record else "--")
        escaped = method.replace("_", r"\_")
        lines.append(escaped + " & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_pareto_plot(summary, methods, output_dir):
    import os
    cache = output_dir / ".matplotlib"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axis = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    for method in methods:
        fov = next(row for row in summary if row["method"] == method and row["category"] == "ALL" and row["metric"] == "fov_ratio_mean")
        stability = next(row for row in summary if row["method"] == method and row["category"] == "ALL" and row["metric"] == "stability_score")
        axis.errorbar(
            fov["mean"], stability["mean"],
            xerr=[[fov["mean"] - fov["ci95_low"]], [fov["ci95_high"] - fov["mean"]]],
            yerr=[[stability["mean"] - stability["ci95_low"]], [stability["ci95_high"] - stability["mean"]]],
            marker="o", capsize=2, label=method,
        )
    axis.set_xlabel("FOV ratio (higher is better)")
    axis.set_ylabel("Low-frequency path ratio (higher is better)")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"stability_fov_pareto.{suffix}", dpi=220)
    plt.close(fig)


def main():
    args = parse_args()
    selected_categories = tuple(args.category)
    loaded = dict(
        load_result(specification, selected_categories)
        for specification in args.result
    )
    if args.baseline not in loaded:
        raise ValueError(f"baseline {args.baseline!r} is not one of {sorted(loaded)}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    summary = []
    categories = sorted(
        {row["category"] for rows in loaded.values() for row in rows.values()}
    )
    for method, rows in loaded.items():
        for category in ["ALL", *categories]:
            selected = [
                row for row in rows.values()
                if category == "ALL" or row["category"] == category
            ]
            for metric in METRICS:
                values = [value for row in selected if (value := finite(row, metric)) is not None]
                if not values:
                    continue
                low, high = bootstrap_mean_ci(values, rng, args.bootstrap_samples)
                summary.append({
                    "method": method, "category": category, "metric": metric,
                    "n": len(values), "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "ci95_low": float(low), "ci95_high": float(high),
                })
    paired = []
    baseline = loaded[args.baseline]
    for method, rows in loaded.items():
        if method == args.baseline:
            continue
        common = sorted(set(baseline) & set(rows))
        for metric, (_, direction) in METRICS.items():
            pairs = []
            for identifier in common:
                first = finite(baseline[identifier], metric)
                second = finite(rows[identifier], metric)
                if first is not None and second is not None:
                    pairs.append((first, second))
            if not pairs:
                continue
            differences = direction * (np.asarray([x[1] for x in pairs]) - np.asarray([x[0] for x in pairs]))
            low, high = bootstrap_mean_ci(differences, rng, args.bootstrap_samples)
            standard_deviation = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
            paired.append({
                "baseline": args.baseline, "method": method, "metric": metric,
                "n": len(differences), "mean_oriented_improvement": float(np.mean(differences)),
                "ci95_low": float(low), "ci95_high": float(high),
                "paired_cohens_dz": float(np.mean(differences) / standard_deviation) if standard_deviation > 0 else float("nan"),
                "p_value": paired_randomization_p(differences, rng, args.permutation_samples),
                "p_holm": float("nan"),
            })
    holm_adjust(paired)
    write_csv(output_dir / "aggregate.csv", summary)
    write_csv(output_dir / "paired_tests.csv", paired)
    methods = list(loaded)
    (output_dir / "table.md").write_text(markdown_table(summary, methods), encoding="utf-8")
    (output_dir / "table.tex").write_text(latex_table(summary, methods), encoding="utf-8")
    make_pareto_plot(summary, methods, output_dir)
    metadata = {
        "baseline": args.baseline, "methods": methods,
        "bootstrap_samples": args.bootstrap_samples,
        "permutation_samples": args.permutation_samples, "seed": args.seed,
        "category_filter": list(selected_categories),
        "statistical_unit": "video",
        "multiple_comparison_correction": "Holm family-wise error rate",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print((output_dir / "table.md").read_text(), end="")
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
