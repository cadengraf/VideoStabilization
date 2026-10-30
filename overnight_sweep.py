"""Run and resume isolated dataset ablations. Configure overnight_sweep.yaml."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from time import monotonic

import numpy as np
import yaml

from evaluate_dataset import compare, run_module, source_rows
from jetson_stabilizer.config import apply_overrides, load_config, profile_path
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


SOURCE_FIELDS = ("id", "input", "reference", "split", "category")
SUMMARY_FIELDS = (
    "variant", "videos", "overrides", "hf_delta", "hf_ci_low", "hf_ci_high",
    "rotation_hf_delta", "translation_hf_delta", "fov_delta", "lf_delta",
    "candidate_hf", "candidate_fov", "candidate_lf", "processing_fps_mean",
    "processing_fps_delta",
    "acceptance_mean", "valid_pixel_min",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_field(rows: list[dict[str, str]], field: str) -> float | None:
    values = []
    for row in rows:
        try:
            number = float(row[field])
        except (KeyError, ValueError, TypeError):
            continue
        if np.isfinite(number):
            values.append(number)
    return float(np.mean(values)) if values else None


def min_field(rows: list[dict[str, str]], field: str) -> float | None:
    values = []
    for row in rows:
        try:
            number = float(row[field])
        except (KeyError, ValueError, TypeError):
            continue
        if np.isfinite(number):
            values.append(number)
    return float(np.min(values)) if values else None


def checked_request(path: Path, request: dict) -> None:
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != request:
            raise SystemExit(
                f"Settings or dataset changed for {path.parent}. "
                "Choose a new output_dir in overnight_sweep.yaml."
            )
    else:
        if any(path.parent.iterdir()):
            raise SystemExit(f"Existing files in {path.parent} have no request.json; choose a new output_dir")
        atomic_json(path, request)


def render_and_score(
    name: str,
    overrides: list[str],
    source_manifest: Path,
    output: Path,
    profile: Path,
    max_frames: int,
    workers: int,
) -> tuple[Path, Path]:
    rendered = output / ("baseline" if name == "baseline" else "variants")
    if name != "baseline":
        rendered /= name
    rendered.mkdir(parents=True, exist_ok=True)
    request = {
        "source_manifest_sha256": sha256(source_manifest),
        "profile": str(profile),
        "profile_sha256": sha256(profile),
        "overrides": overrides,
        "max_frames": max_frames,
        "foreground_guard": True,
        "codec": "mp4v",
    }
    checked_request(rendered / "request.json", request)
    metadata_path = rendered / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key, expected in (
            ("source_manifest_sha256", request["source_manifest_sha256"]),
            ("config_sha256", request["profile_sha256"]),
            ("overrides", overrides),
            ("max_frames", max_frames),
            ("foreground_guard", True),
            ("codec", "mp4v"),
        ):
            if metadata.get(key) != expected:
                raise SystemExit(f"Existing {name} render has different {key}")
    render_manifest = rendered / "manifest.csv"
    metrics = rendered / "metrics" / "per_video.csv"
    source_count = len(read_csv(source_manifest))
    rendered_rows = read_csv(render_manifest) if render_manifest.is_file() else []
    render_complete = (
        metadata_path.is_file()
        and len(rendered_rows) == source_count
        and all(
            row["status"] == "ok" and Path(row["output"]).is_file()
            for row in rendered_rows
        )
    )
    if not render_complete:
        command = [
            str(source_manifest), "--method", "jetsonstab", "--config", str(profile),
            "--output-dir", str(rendered), "--foreground-guard", "--fail-fast",
            "--max-frames", str(max_frames),
        ]
        for override in overrides:
            command += ["--set", override]
        run_module("jetson_stabilizer.benchmarking.paper.render_manifest", *command)
    metric_complete = (
        metrics.is_file()
        and len(read_csv(metrics)) == source_count
        and all(row["status"] == "ok" for row in read_csv(metrics))
    )
    if not metric_complete:
        run_module(
            "jetson_stabilizer.benchmarking.paper.paper_metrics",
            str(render_manifest), "--output-dir", str(metrics.parent),
            "--method", name, "--workers", str(workers), "--fail-fast",
            "--resume", "--max-frames", str(max_frames),
        )
    return render_manifest, metrics


def main() -> int:
    use_project_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "overnight_sweep.yaml")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.expanduser().read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise SystemExit("Sweep config must be a YAML mapping")
    dataset = settings.get("dataset", "motionstab")
    category = settings.get("category", "QuickRotation")
    dataset_root = settings.get("dataset_root")
    if dataset not in {"motionstab", "deepstab"}:
        raise SystemExit("dataset must be motionstab or deepstab")
    if dataset == "deepstab" and category:
        raise SystemExit("Set category: '' for deepstab")
    root = Path(dataset_root) if dataset_root else None
    rows = source_rows(dataset, root)
    if category:
        rows = [row for row in rows if row["category"] == category]
    if not rows:
        raise SystemExit("No videos matched dataset and category")
    max_frames = int(settings.get("max_frames", 0))
    workers = int(settings.get("metric_workers", 1))
    max_hours = float(settings.get("max_hours", 0))
    if max_frames < 0 or workers < 1 or max_hours < 0:
        raise SystemExit("max_frames and max_hours must be nonnegative; metric_workers must be positive")
    output_value = Path(settings.get("output_dir", "results/overnight/quickrotation-jetson"))
    output = (output_value if output_value.is_absolute() else REPO_ROOT / output_value).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_manifest = output / "source_manifest.csv"
    if source_manifest.is_file():
        if read_csv(source_manifest) != rows:
            raise SystemExit("Output directory has a different source manifest; change output_dir")
    else:
        atomic_csv(source_manifest, rows, SOURCE_FIELDS)
    variants = settings.get("variants", {})
    if not isinstance(variants, dict) or not variants:
        raise SystemExit("variants must be a nonempty YAML mapping")
    enabled = []
    profile = profile_path("jetson").resolve()
    for name, spec in variants.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise SystemExit(f"Invalid variant name {name!r}")
        if not isinstance(spec, dict):
            raise SystemExit(f"Variant {name} must be a YAML mapping")
        if not spec.get("enabled", True):
            continue
        overrides = spec.get("overrides", [])
        if not isinstance(overrides, list) or not overrides or not all(isinstance(item, str) for item in overrides):
            raise SystemExit(f"Variant {name} needs a nonempty list of overrides")
        apply_overrides(load_config(profile), overrides)
        enabled.append((name, overrides))
    if not enabled:
        raise SystemExit("No variants enabled")
    print(f"{len(rows)} {category or dataset} videos; {len(enabled)} variants; output: {output}", flush=True)
    started = monotonic()
    baseline_manifest, baseline_metrics = render_and_score(
        "baseline", [], source_manifest, output, profile, max_frames, workers
    )
    baseline_fps = mean_field(read_csv(baseline_manifest), "processing_fps")
    summaries = []
    for index, (name, overrides) in enumerate(enabled, start=1):
        if max_hours and monotonic() - started >= max_hours * 3600:
            print(f"Time budget reached before {name}; rerun the same command to continue.", flush=True)
            break
        print(f"\nVariant {index}/{len(enabled)}: {name} ({', '.join(overrides)})", flush=True)
        render_manifest, candidate_metrics = render_and_score(
            name, overrides, source_manifest, output, profile, max_frames, workers
        )
        comparison_path = render_manifest.parent / "comparison.json"
        if comparison_path.is_file():
            comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        else:
            comparison = compare(baseline_metrics, candidate_metrics)
            comparison.update(variant=name, overrides=overrides, dataset=dataset, category=category)
            atomic_json(comparison_path, comparison)
        metrics = comparison["metrics"]
        hf = metrics["independent_hf_reduction_percent"]
        manifest_rows = read_csv(render_manifest)
        candidate_fps = mean_field(manifest_rows, "processing_fps")
        summary = {
            "variant": name,
            "videos": comparison["videos"],
            "overrides": " | ".join(overrides),
            "hf_delta": hf["paired_delta_mean"],
            "hf_ci_low": hf["paired_delta_ci95"][0],
            "hf_ci_high": hf["paired_delta_ci95"][1],
            "rotation_hf_delta": metrics["rotation_hf_reduction_percent"]["paired_delta_mean"],
            "translation_hf_delta": metrics["translation_hf_reduction_percent"]["paired_delta_mean"],
            "fov_delta": metrics["fov_ratio_mean"]["paired_delta_mean"],
            "lf_delta": metrics["stability_score"]["paired_delta_mean"],
            "candidate_hf": hf["candidate_mean"],
            "candidate_fov": metrics["fov_ratio_mean"]["candidate_mean"],
            "candidate_lf": metrics["stability_score"]["candidate_mean"],
            "processing_fps_mean": candidate_fps,
            "processing_fps_delta": (
                candidate_fps - baseline_fps
                if candidate_fps is not None and baseline_fps is not None else None
            ),
            "acceptance_mean": mean_field(manifest_rows, "estimate_acceptance_fraction"),
            "valid_pixel_min": min_field(manifest_rows, "minimum_valid_pixel_ratio"),
        }
        summaries.append(summary)
        atomic_csv(output / "summary.csv", summaries, SUMMARY_FIELDS)
        atomic_json(output / "summary.json", {"dataset": dataset, "category": category, "results": summaries})
        print(
            f"Completed {name}: ΔHF {summary['hf_delta']:+.3f} "
            f"[{summary['hf_ci_low']:+.3f}, {summary['hf_ci_high']:+.3f}], "
            f"ΔFOV {summary['fov_delta']:+.4f}, ΔLF {summary['lf_delta']:+.4f}",
            flush=True,
        )
    print(f"Results: {output / 'summary.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
