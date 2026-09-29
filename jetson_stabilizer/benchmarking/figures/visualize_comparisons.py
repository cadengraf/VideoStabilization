"""Build honest comparison figures and synchronized videos from saved results.

Usage: python -m jetson_stabilizer.benchmarking.figures.visualize_comparisons --bundle /path/to/jetson_causal_bundle_v2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CLIPS = ("Regular", "QuickRotation")
METHODS = ("selected", "deshake")
COLORS = {"selected": "#087f8c", "deshake": "#d17a22"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_saved_results(bundle: Path) -> tuple[dict, dict, dict]:
    provenance = json.loads((ROOT / "docs/paper/generated/causal_run_provenance.json").read_text())
    run_path = bundle / "causal-measurements/run.json"
    if sha256(run_path) != provenance["run_manifest_sha256"]:
        raise ValueError("Saved run manifest does not match paper provenance")
    run = json.loads(run_path.read_text())
    if run["status"] != "complete" or run["repeats"] != 5:
        raise ValueError("Expected a complete five-repeat run")
    if run["freeze_sha256"] != provenance["freeze_sha256"]:
        raise ValueError("Frozen source does not match paper provenance")
    quality = {}
    for method in (*METHODS, "identity"):
        relative = f"causal-analysis/{method}/per_video.csv"
        path = bundle / relative
        if sha256(path) != provenance["sources"][relative]:
            raise ValueError(f"Quality CSV does not match paper provenance: {relative}")
        with path.open(newline="") as source:
            quality[method] = {row["id"]: row for row in csv.DictReader(source)}
        if set(quality[method]) != set(CLIPS):
            raise ValueError(f"Incomplete quality data: {method}")
    return run, quality, provenance


def grouped_records(run: dict) -> dict:
    groups = {}
    for record in run["records"]:
        key = record["category"], record["method"], record["mode"]
        groups.setdefault(key, []).append(record)
    for clip in CLIPS:
        for method in METHODS:
            if len(groups.get((clip, method, "encoded"), [])) != 5:
                raise ValueError(f"Expected five encoded trials for {clip}/{method}")
    return groups


def plot_jetson(groups: dict, quality: dict, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8), layout="constrained")
    positions = np.arange(len(CLIPS))
    width = 0.34
    specs = [
        (axes[0, 0], "Encoded whole-worker throughput", "Frames/s", "wall_fps", True),
        (axes[0, 1], "Independent high-frequency reduction", "% vs source", "independent_hf_reduction_percent", False),
        (axes[1, 0], "Sampled process-tree memory", "Peak sampled MB", "sampled_process_tree_rss_mb", True),
        (axes[1, 1], "Mean board power", "W", "mean_board_w", True),
    ]
    for ax, title, ylabel, metric, is_system in specs:
        for offset, method in enumerate(METHODS):
            values, errors = [], []
            for clip in CLIPS:
                if is_system:
                    trials = [float(row[metric]) for row in groups[clip, method, "encoded"]]
                    values.append(statistics.mean(trials))
                    errors.append(statistics.stdev(trials))
                else:
                    value = float(quality[method][clip][metric])
                    values.append(value * 100 if metric == "fov_ratio_mean" else value)
                    errors.append(0)
            x = positions + (offset - 0.5) * width
            bars = ax.bar(x, values, width, yerr=errors if is_system else None,
                          color=COLORS[method], label="JetsonStab" if method == "selected" else "FFmpeg deshake",
                          capsize=4, edgecolor="white", linewidth=0.8)
            for bar, value in zip(bars, values):
                y = value + (1.8 if metric == "independent_hf_reduction_percent" else 0.8)
                if value < 0:
                    y = value - 5
                ax.text(bar.get_x() + bar.get_width() / 2, y, f"{value:.1f}",
                        ha="center", va="bottom", fontsize=9, weight="bold")
        ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=12)
        ax.set_ylabel(ylabel)
        ax.set_xticks(positions, CLIPS)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        if metric == "wall_fps":
            ax.axhline(30, color="#5b6470", linestyle="--", linewidth=1, label="30 fps reference")
            ax.set_ylim(0, 48)
        elif metric == "independent_hf_reduction_percent":
            ax.axhline(0, color="#5b6470", linewidth=1)
            ax.set_ylim(-20, 85)
        elif metric == "sampled_process_tree_rss_mb":
            ax.set_ylim(0, 125)
        else:
            ax.set_ylim(0, 11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=3, frameon=False)
    fig.suptitle("Matched Jetson comparison: speed is strong; fast rotation remains hard",
                 fontsize=17, weight="bold", y=1.035)
    fig.text(0.5, -0.085,
             "Two 720p development clips • five encoded trials per method • quality scored on first encoded output. "
             "Whole-worker FPS is not a per-frame deadline guarantee. Sampled RSS may miss peaks and double-count shared pages.",
             ha="center", fontsize=9, color="#39434e")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table_value(path: Path, method: str, column: int) -> float:
    for line in path.read_text().splitlines():
        cells = [cell.strip().replace("\\\\", "") for cell in line.split("&")]
        if cells[0] == method:
            return float(cells[column])
    raise ValueError(f"Missing {method} in {path}")


def plot_broader_quality(output: Path) -> None:
    motion = ROOT / "docs/paper/generated/motionstab_table.tex"
    deep = ROOT / "docs/paper/generated/deepstab_table.tex"
    panels = [
        ("MotionStab · 220 videos", motion, [("JetsonStab", "risk", "#087f8c"),
                                          ("NNDVS", "nndvs", "#8367a6")]),
        ("DeepStab · 60 pairs", deep, [("JetsonStab", "risk", "#087f8c"),
                                       ("libvidstab (offline)", "libvidstab", "#738291")]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, (title, table, rows) in zip(axes, panels):
        labels = [item[0] for item in rows]
        values = [table_value(table, item[1], 2) for item in rows]
        ax.barh(labels, values, color=[item[2] for item in rows], height=0.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 90)
        ax.set_xlabel("Mean independent high-frequency reduction (%)")
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        for y, value in enumerate(values):
            ax.text(value + 1.5, y, f"{value:.1f}%", va="center", weight="bold")
    fig.suptitle("Broader quality context: stronger smoothing exists, with different constraints",
                 weight="bold", fontsize=15)
    fig.text(0.5, -0.035,
             "Historical dataset results; these are not matched Jetson throughput tests. "
             "NNDVS uses official outputs; libvidstab is two-pass and noncausal.",
             ha="center", fontsize=9, color="#39434e")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)



def paired_rows(root: Path, baseline: str, expected_count: int) -> tuple[list[dict], list[dict], dict]:
    paths = [root / "risk/metrics/per_video.csv", root / baseline / "metrics/per_video.csv"]
    tables = []
    for path in paths:
        with path.open(newline="") as source:
            table = {row["id"]: row for row in csv.DictReader(source)}
        if len(table) != expected_count or any(row["status"] != "ok" for row in table.values()):
            raise ValueError(f"Incomplete or failed direct comparison: {path}")
        tables.append(table)
    if set(tables[0]) != set(tables[1]):
        raise ValueError(f"Methods use different video manifests: {root}")
    ours, other = [], []
    for video_id in sorted(tables[0]):
        a, b = tables[0][video_id], tables[1][video_id]
        if (a["input"], a["frames"], a["fps"]) != (b["input"], b["frames"], b["fps"]):
            raise ValueError(f"Methods use different source frames: {video_id}")
        ours.append(a)
        other.append(b)
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    return ours, other, hashes


def plot_paired_quality(motion_root: Path, deep_root: Path, png: Path, pdf: Path, provenance: Path) -> None:
    studies = [
        ("MotionStab: JetsonStab vs NNDVS", motion_root, "nndvs", 220),
        ("DeepStab: JetsonStab vs libvidstab", deep_root, "libvidstab", 60),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.0), layout="constrained")
    report = {"metric": "independent_hf_reduction_percent", "higher_is_better": True,
              "scope": "Paired same-video output evaluation; no matched hardware throughput claim", "studies": {}}
    for ax, (title, root, baseline, count) in zip(axes, studies):
        ours, other, hashes = paired_rows(root, baseline, count)
        x = np.array([float(row[report["metric"]]) for row in ours])
        y = np.array([float(row[report["metric"]]) for row in other])
        gap = y - x
        rng = np.random.default_rng(2026)
        samples = rng.integers(0, count, size=(10000, count))
        interval = np.percentile(gap[samples].mean(axis=1), [2.5, 97.5])
        for category in sorted({row["category"] for row in ours}):
            mask = np.array([row["category"] == category for row in ours])
            ax.scatter(x[mask], y[mask], s=24 if count > 100 else 34,
                       alpha=0.62, edgecolors="none", label=category)
        limits = (-18, 98)
        ax.plot(limits, limits, linestyle="--", color="#46515d", linewidth=1.2)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10, weight="bold")
        ax.set_xlabel("JetsonStab HF reduction (%)")
        ax.set_ylabel(f"{baseline} HF reduction (%)")
        ax.text(0.04, 0.96,
                f"JetsonStab higher: {int(np.sum(x > y))}/{count} videos\n"
                f"Mean {baseline} advantage: {gap.mean():.1f} points",
                transform=ax.transAxes, va="top", fontsize=7.5,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
        if count > 100:
            ax.legend(loc="lower right", fontsize=6.3, frameon=False, ncol=2)
        category_counts = {}
        for category in sorted({row["category"] for row in ours}):
            mask = np.array([row["category"] == category for row in ours])
            category_counts[category] = {
                "n": int(mask.sum()),
                "jetsonstab_higher_count": int(np.sum(x[mask] > y[mask])),
            }
        report["studies"][baseline] = {
            "n": count, "jetsonstab_higher_count": int(np.sum(x > y)),
            "category_counts": category_counts,
            "baseline_higher_count": int(np.sum(y > x)),
            "mean_jetsonstab": float(x.mean()), "mean_baseline": float(y.mean()),
            "mean_baseline_minus_jetsonstab": float(gap.mean()),
            "paired_bootstrap_95_percent_interval": interval.tolist(),
            "source_sha256": hashes,
        }
    fig.suptitle("Direct same-video comparisons: quality still trails stronger baselines",
                 fontsize=11.5, weight="bold")
    fig.savefig(png, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    report["figure_sha256"] = {"paired_quality.pdf": sha256(pdf), "paired_quality.png": sha256(png)}
    provenance.write_text(json.dumps(report, indent=2) + "\n")


def make_video(bundle: Path, run: dict, clip: str, output: Path) -> None:
    paths = [bundle / "causal-measurements" / clip / "encoded" / f"{method}-1" / "output.mp4"
             for method in ("identity", "selected", "deshake")]
    for path in paths:
        relative = str(path.relative_to(bundle / "causal-measurements"))
        expected = run["artifact_sha256"].get(relative)
        if expected is None or sha256(path) != expected:
            raise ValueError(f"Video does not match saved measurement hash: {path}")
    labels = ("Unstabilized", "JetsonStab", "FFmpeg deshake")
    filters = []
    for index, label in enumerate(labels):
        filters.append(
            f"[{index}:v]scale=640:360:flags=lanczos,"
            f"drawtext=text='{label}':fontcolor=white:fontsize=25:"
            f"box=1:boxcolor=black@0.72:boxborderw=10:x=16:y=16[v{index}]"
        )
    filters.append("[v0][v1][v2]hstack=inputs=3[v]")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for path in paths:
        command += ["-i", str(path)]
    command += ["-filter_complex", ";".join(filters), "-map", "[v]", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", str(output)]
    subprocess.run(command, check=True)



def make_paired_video(ours: dict, other: dict, baseline: str, output: Path) -> dict:
    fps = float(ours["fps"])
    count = int(ours["frames"])
    paths = [Path(ours["input"]), Path(ours["output"]), Path(other["output"])]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError(f"Missing paired source/output for {ours['id']}")
    labels = ("Unstabilized", "JetsonStab", baseline)
    filters = []
    for index, label in enumerate(labels):
        filters.append(
            f"[{index}:v]setpts=N/({fps}*TB),"
            "scale=640:360:force_original_aspect_ratio=decrease:flags=lanczos,"
            "pad=640:360:(ow-iw)/2:(oh-ih)/2,"
            f"drawtext=text='{label}':fontcolor=white:fontsize=25:"
            f"box=1:boxcolor=black@0.72:boxborderw=10:x=16:y=16[v{index}]"
        )
    filters.append("[v0][v1][v2]hstack=inputs=3[v]")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for path in paths:
        command += ["-i", str(path)]
    command += ["-filter_complex", ";".join(filters), "-map", "[v]", "-an",
                "-r", str(fps), "-frames:v", str(count),
                "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "23", "-pix_fmt", "yuv420p", str(output)]
    subprocess.run(command, check=True)
    return {
        "video_id": ours["id"], "frames": count, "source_fps": fps,
        "jetsonstab_hf_reduction_percent": float(ours["independent_hf_reduction_percent"]),
        "baseline_hf_reduction_percent": float(other["independent_hf_reduction_percent"]),
        "selection": "median paired difference within the indicated group",
        "input_and_output_sha256": {str(path): sha256(path) for path in paths},
    }


def build_paired_videos(motion_root: Path, deep_root: Path, output: Path) -> None:
    manifest = {}
    for corpus, root, baseline, count in (
        ("motionstab", motion_root, "nndvs", 220),
        ("deepstab", deep_root, "libvidstab", 60),
    ):
        ours, other, _ = paired_rows(root, baseline, count)
        pairs = sorted(
            ((float(b["independent_hf_reduction_percent"])
              - float(a["independent_hf_reduction_percent"]), a, b)
             for a, b in zip(ours, other)),
            key=lambda item: item[0],
        )
        gap, a, b = pairs[len(pairs) // 2]
        name = f"{corpus}_median_gap"
        manifest[name] = make_paired_video(a, b, baseline, output / f"{name}.mp4")
        if corpus == "motionstab":
            wins = [item for item in pairs if item[0] < 0]
            gap, a, b = wins[len(wins) // 2]
            name = "motionstab_jetsonstab_win"
            manifest[name] = make_paired_video(a, b, baseline, output / f"{name}.mp4")
    (output / "paired_video_selection.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--figures", type=Path, default=ROOT / "docs/research/figures")
    parser.add_argument("--videos", type=Path, default=ROOT / "results/outputs/comparison")
    parser.add_argument("--motion-root", type=Path, help="saved 220-video MotionStab comparison")
    parser.add_argument("--deep-root", type=Path, help="saved 60-video DeepStab comparison")
    parser.add_argument("--paired-videos", action="store_true", help="also render objective same-video examples")
    args = parser.parse_args()
    bundle = args.bundle.expanduser().resolve()
    run, quality, _ = read_saved_results(bundle)
    groups = grouped_records(run)
    args.figures.mkdir(parents=True, exist_ok=True)
    args.videos.mkdir(parents=True, exist_ok=True)
    plot_jetson(groups, quality, args.figures / "matched_jetson.png")
    plot_broader_quality(args.figures / "broader_quality.png")
    paper = ROOT / "docs/paper/generated"
    final = json.loads((paper / "final_provenance.json").read_text())
    motion = args.motion_root or ROOT / final["motionstab_result"] / "motionstab"
    deep = args.deep_root or ROOT / final["deepstab_result"]
    plot_paired_quality(motion, deep, args.figures / "paired_quality.png",
                        paper / "paired_quality.pdf", paper / "paired_quality_provenance.json")
    for clip in CLIPS:
        make_video(bundle, run, clip, args.videos / f"{clip.lower()}_side_by_side.mp4")
    if args.paired_videos:
        build_paired_videos(motion, deep, args.videos)
    print(f"Figures: {args.figures}; videos: {args.videos}")


if __name__ == "__main__":
    main()
