"""Compare a fixed-zoom candidate with saved JetsonStab baselines.

Run `python evaluate_zoom104.py`; settings are in zoom104_experiment.yaml.
This renders candidate videos, scores both sides, and resumes completed work.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from jetson_stabilizer.config import profile_path
from jetson_stabilizer.workflows import REPO_ROOT


METRICS = (
    "independent_hf_reduction_percent",
    "translation_hf_reduction_percent",
    "rotation_hf_reduction_percent",
    "fov_ratio_mean",
    "valid_output_coverage_mean",
    "valid_output_coverage_p05",
    "retained_source_area_mean",
    "retained_source_area_p05",
    "distortion_score_min",
    "tile_correlation_mean",
)


def path(value: str) -> Path:
    candidate = Path(value).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (REPO_ROOT / candidate).resolve()


def digest(filename: Path) -> str:
    return hashlib.sha256(filename.read_bytes()).hexdigest()


def rows(filename: Path) -> list[dict[str, str]]:
    with filename.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run(module: str, *arguments: str) -> None:
    subprocess.run([sys.executable, "-m", module, *map(str, arguments)],
                   cwd=REPO_ROOT, check=True)


def validate_baseline(directory: Path, profile: Path) -> tuple[Path, Path]:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    source = path(metadata["source_manifest"])
    manifest = directory / "manifest.csv"
    if (metadata.get("method") != "jetsonstab"
            or metadata.get("config_sha256") != digest(profile)
            or metadata.get("source_manifest_sha256") != digest(source)
            or metadata.get("overrides") != []
            or metadata.get("max_frames") != 0
            or metadata.get("foreground_guard") is not True
            or metadata.get("codec") != "mp4v"
            or not manifest.is_file()):
        raise ValueError(f"Baseline settings or manifest changed: {directory}")
    saved = rows(manifest)
    original = rows(source)
    if (len(saved) != len(original)
            or {item["id"] for item in saved} != {item["id"] for item in original}
            or any(item.get("status") != "ok" or not path(item["output"]).is_file()
                   for item in saved)):
        raise ValueError(f"Baseline is incomplete: {directory}")
    sources = {item["id"]: path(item["input"]) for item in original}
    if any(path(item["input"]) != sources[item["id"]] for item in saved):
        raise ValueError(f"Baseline source videos differ from manifest: {directory}")
    return source, manifest


def checked_request(directory: Path, request: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    filename = directory / "request.json"
    if filename.is_file():
        if json.loads(filename.read_text(encoding="utf-8")) != request:
            raise ValueError(f"Settings changed; choose a new output_dir: {directory}")
    elif any(directory.iterdir()):
        raise ValueError(f"Existing directory has no request.json: {directory}")
    else:
        filename.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")


def score(manifest: Path, directory: Path, workers: int) -> Path:
    run("jetson_stabilizer.benchmarking.paper.paper_metrics",
        manifest, "--output-dir", directory, "--workers", workers,
        "--skip-reference", "--resume", "--fail-fast")
    return directory / "per_video.csv"


def paired_table(dataset: str, baseline_path: Path, candidate_path: Path,
                 directory: Path) -> None:
    baseline = {item["id"]: item for item in rows(baseline_path)
                if item.get("status") == "ok"}
    candidate = {item["id"]: item for item in rows(candidate_path)
                 if item.get("status") == "ok"}
    if not baseline or set(baseline) != set(candidate):
        raise ValueError(f"Missing or unmatched results for {dataset}")
    for identifier in baseline:
        if path(baseline[identifier]["input"]) != path(candidate[identifier]["input"]):
            raise ValueError(f"Input mismatch for {identifier}")
    categories = ["ALL", *sorted({item["category"] for item in baseline.values()})]
    rng = np.random.default_rng(2026)
    table = []
    for category in categories:
        identifiers = sorted(identifier for identifier, item in baseline.items()
                             if category == "ALL" or item["category"] == category)
        for metric in METRICS:
            before = np.array([float(baseline[key][metric]) for key in identifiers])
            after = np.array([float(candidate[key][metric]) for key in identifiers])
            if not np.all(np.isfinite(before) & np.isfinite(after)):
                raise ValueError(f"Nonfinite {metric} in {dataset}/{category}")
            difference = after - before
            draws = rng.choice(difference, size=(5000, len(difference)), replace=True)
            low, high = np.percentile(draws.mean(axis=1), (2.5, 97.5))
            table.append({
                "dataset": dataset, "category": category, "metric": metric,
                "videos": len(identifiers), "baseline_mean": float(before.mean()),
                "zoom104_mean": float(after.mean()), "paired_delta": float(difference.mean()),
                "ci95_low": float(low), "ci95_high": float(high),
            })
    output = directory / "paired_table.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"{dataset}: {len(baseline)} paired videos; results: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="zoom104_experiment.yaml")
    args = parser.parse_args()
    settings = yaml.safe_load(path(args.config).read_text(encoding="utf-8"))
    zoom = float(settings["min_zoom"])
    if not 1.0 <= zoom < 1.08:
        raise ValueError("min_zoom must be in [1.0, 1.08) for this experiment")
    workers = int(settings.get("metric_workers", 2))
    if workers < 1:
        raise ValueError("metric_workers must be positive")
    profile = profile_path("jetson")
    destination = path(settings["output_dir"])
    for dataset, entry in settings["datasets"].items():
        if not entry.get("enabled", True):
            continue
        baseline = path(entry["baseline"])
        source, baseline_manifest = validate_baseline(baseline, profile)
        output = destination / dataset
        request = {"baseline": str(baseline), "source_sha256": digest(source),
                   "profile_sha256": digest(profile), "min_zoom": zoom,
                   "metric_workers": workers}
        checked_request(output, request)
        candidate = output / "zoom104"
        run("jetson_stabilizer.benchmarking.paper.render_manifest",
            source, "--method", "jetsonstab", "--config", profile,
            "--output-dir", candidate, "--foreground-guard", "--fail-fast",
            "--set", f"crop.min_zoom={zoom}")
        before = score(baseline_manifest, output / "baseline_metrics", workers)
        after = score(candidate / "manifest.csv", output / "zoom104_metrics", workers)
        paired_table(dataset, before, after, output)


if __name__ == "__main__":
    main()
