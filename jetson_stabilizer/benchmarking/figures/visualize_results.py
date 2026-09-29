"""Build repo-local comparison figures from saved, source-checked results.

Run from the repository root:
    .venv/bin/python -m jetson_stabilizer.benchmarking.figures.visualize_results

This does not rerun stabilization or benchmark the Jetson. The output frames are
illustrations only; scale-based FOV is excluded from cross-method graphs because
it does not account for black or synthesized borders.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from jetson_stabilizer.benchmarking.figures.visualize_comparisons import (
    CLIPS,
    ROOT,
    grouped_records,
    paired_rows,
    plot_jetson,
    read_saved_results,
    sha256,
)

CATEGORIES = ("Regular", "QuickRotation", "Crowd", "Parallax", "Zooming")


def video_frame(path: Path, fraction: float = 0.35) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(path)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, round((count - 1) * fraction)))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"Cannot read representative frame: {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def plot_categories(ours: list[dict], other: list[dict], output: Path) -> dict:
    """Plot paired quality without implying that scale-FOV measures border exposure."""
    fig = plt.figure(figsize=(14, 8.7), facecolor="white")
    grid = GridSpec(3, 5, figure=fig, height_ratios=(1.2, 1.5, 1.8),
                    left=0.08, right=0.985, bottom=0.12, top=0.82,
                    hspace=0.37, wspace=0.12)
    means = {"JetsonStab": [], "NNDVS": []}
    differences = []
    labels = []
    summary = {}
    for index, category in enumerate(CATEGORIES):
        pairs = [(a, b) for a, b in zip(ours, other) if a["category"] == category]
        if not pairs:
            raise ValueError(f"No paired videos in {category}")
        thumb = fig.add_subplot(grid[0, index])
        thumb.imshow(video_frame(Path(pairs[0][0]["input"])))
        thumb.set_title(category, fontsize=11, weight="bold")
        thumb.axis("off")
        jetsonstab = np.array([float(a["independent_hf_reduction_percent"]) for a, _ in pairs])
        nndvs = np.array([float(b["independent_hf_reduction_percent"]) for _, b in pairs])
        means["JetsonStab"].append(float(jetsonstab.mean()))
        means["NNDVS"].append(float(nndvs.mean()))
        differences.append(jetsonstab - nndvs)
        wins = int(np.sum(jetsonstab > nndvs))
        labels.append(f"{category}\n{wins}/{len(pairs)} wins")
        summary[category] = {
            "videos": len(pairs), "jetsonstab_wins": wins,
            "jetsonstab_mean_hf_reduction_percent": float(jetsonstab.mean()),
            "nndvs_mean_hf_reduction_percent": float(nndvs.mean()),
            "median_paired_jetsonstab_minus_nndvs_points": float(np.median(jetsonstab - nndvs)),
        }

    ax = fig.add_subplot(grid[1, :])
    positions = np.arange(len(CATEGORIES))
    for offset, (method, color) in enumerate((("JetsonStab", "#087f8c"), ("NNDVS", "#d17a22"))):
        bars = ax.bar(positions + (offset - 0.5) * 0.35, means[method], 0.35,
                      color=color, label=method, edgecolor="white")
        for bar, value in zip(bars, means[method]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    value + (2 if value >= 0 else -3), f"{value:.1f}",
                    ha="center", va="bottom" if value >= 0 else "top", fontsize=9)
    ax.axhline(0, color="#52606d", linewidth=1)
    ax.set_ylim(-18, 85)
    ax.set_xlim(-0.6, len(CATEGORIES) - 0.4)
    ax.set_ylabel("Mean shake reduction (%)")
    ax.set_xticks(positions, [""] * len(CATEGORIES))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, frameon=False)

    ax = fig.add_subplot(grid[2, :])
    rng = np.random.default_rng(2026)
    for index, values in enumerate(differences):
        ax.scatter(rng.normal(index, 0.075, len(values)), values,
                   s=13, color="#087f8c" if index == 4 else "#596b7a",
                   alpha=0.42, linewidths=0)
    box = ax.boxplot(differences, positions=positions, widths=0.42,
                     patch_artist=True, showfliers=False,
                     medianprops={"color": "#1c2733", "linewidth": 2})
    for patch in box["boxes"]:
        patch.set_facecolor("#bbdfe0")
        patch.set_alpha(0.8)
    ax.axhline(0, color="#52606d", linewidth=1)
    ax.set_xlim(-0.6, len(CATEGORIES) - 0.4)
    ax.set_ylabel("JetsonStab − NNDVS\nshake reduction (points)")
    ax.set_xticks(positions, labels)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.suptitle("MotionStab: same-video quality comparison (220 videos)",
                 fontsize=18, weight="bold", y=0.975)
    fig.text(0.5, 0.91,
             "Bars: category means. Dots: paired videos. Boxes: median and middle 50%. Above zero favors JetsonStab.",
             ha="center", fontsize=10, color="#39434e")
    fig.text(0.5, 0.035,
             "MotionStab informed method development. These are quality scores, not matched Jetson speeds. Border-blind scale FOV is omitted.",
             ha="center", fontsize=9, color="#39434e")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return summary


def plot_border_examples(bundle: Path, run: dict, output: Path) -> None:
    """Show corresponding saved frames without assigning an unmeasured coverage score."""
    methods = (("identity", "Input through common encoder"),
               ("selected", "JetsonStab"), ("deshake", "FFmpeg deshake"))
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), layout="constrained")
    for row, clip in enumerate(CLIPS):
        for column, (method, label) in enumerate(methods):
            path = bundle / "causal-measurements" / clip / "encoded" / f"{method}-1" / "output.mp4"
            relative = str(path.relative_to(bundle / "causal-measurements"))
            if sha256(path) != run["artifact_sha256"].get(relative):
                raise ValueError(f"Saved video does not match run manifest: {relative}")
            axes[row, column].imshow(video_frame(path))
            axes[row, column].set_title(f"{clip} · {label}", fontsize=11, weight="bold")
            axes[row, column].axis("off")
    fig.suptitle("Matched Jetson outputs: frame examples at 35% of each clip",
                 fontsize=17, weight="bold")
    fig.text(0.5, -0.02,
             "Illustrative frames only. JetsonStab crops; deshake mirrors borders. Retained original source area has not been measured here.",
             ha="center", fontsize=9, color="#39434e")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path,
                        default=Path.home() / "VIDSTAB/jetson_causal_bundle_v2")
    parser.add_argument("--figures", type=Path,
                        default=ROOT / "docs/research/figures")
    args = parser.parse_args()
    bundle = args.bundle.expanduser().resolve()
    figures = args.figures.expanduser().resolve()
    figures.mkdir(parents=True, exist_ok=True)
    run, quality, provenance = read_saved_results(bundle)
    groups = grouped_records(run)
    motion_root = ROOT / "results/submission/dd2302a0afe8/motionstab"
    ours, other, source_hashes = paired_rows(motion_root, "nndvs", 220)
    summary = plot_categories(ours, other, figures / "motionstab_categories.png")
    plot_jetson(groups, quality, figures / "matched_jetson.png")
    plot_border_examples(bundle, run, figures / "border_examples.png")
    report = {
        "scope": "Saved results only; no new Jetson or dataset run",
        "border_metric": "Not reported: scale-based FOV excludes black or synthesized border exposure",
        "motionstab_source_sha256": source_hashes,
        "jetson_run_manifest_sha256": provenance["run_manifest_sha256"],
        "jetson_quality_source_sha256": {
            key: value for key, value in provenance["sources"].items()
            if key.endswith("/per_video.csv")
        },
        "motionstab_category_summary": summary,
        "figures_sha256": {
            name: sha256(figures / name)
            for name in ("motionstab_categories.png", "matched_jetson.png", "border_examples.png")
        },
    }
    (figures / "corrected_figures_provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Corrected figures: {figures}")


if __name__ == "__main__":
    main()
