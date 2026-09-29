"""Verify the completed matched causal bundle and stage its paper artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_hashes(root: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = root / name
        if sha256(path) != expected:
            raise SystemExit(f"Hash mismatch: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.expanduser().resolve()
    output = Path(__file__).resolve().parent / "generated"
    freeze_path = bundle / "freeze.json"
    run_path = bundle / "causal-measurements" / "run.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("status") != "complete" or run.get("smoke_only"):
        raise SystemExit("A complete non-smoke run is required")
    if run["freeze_sha256"] != sha256(freeze_path):
        raise SystemExit("Run does not match the frozen source manifest")
    verified_hashes(bundle / "source", freeze["source_sha256"])
    verified_hashes(bundle / "causal-measurements", run["artifact_sha256"])
    if run["repeats"] != 5 or len(run["records"]) != 60:
        raise SystemExit("Expected five repetitions of all 12 clip/method/path conditions")

    groups = defaultdict(list)
    for record in run["records"]:
        groups[(record["category"], record["method"], record["mode"])].append(record)
    expected = {
        (clip, method, mode)
        for clip in ("Regular", "QuickRotation")
        for method in ("selected", "deshake", "identity")
        for mode in ("no-encode", "encoded")
    }
    if set(groups) != expected or any(len(records) != 5 for records in groups.values()):
        raise SystemExit("Missing or duplicated benchmark condition")

    lines = [
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"Clip & Method & Path & Wall FPS $\pm$ SD & RSS MB & Board W \\",
        r"\midrule",
    ]
    for clip in ("Regular", "QuickRotation"):
        for mode in ("no-encode", "encoded"):
            for method in ("selected", "deshake"):
                records = groups[(clip, method, mode)]
                speeds = [float(row["wall_fps"]) for row in records]
                rss = max(float(row["sampled_process_tree_rss_mb"]) for row in records)
                power = mean(float(row["mean_board_w"]) for row in records)
                lines.append(
                    f"{clip} & {method} & {mode} & {mean(speeds):.2f} $\\pm$ "
                    f"{stdev(speeds):.2f} & {rss:.1f} & {power:.2f} " + r"\\"
                )
        lines.append(r"\midrule" if clip == "Regular" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    output.mkdir(parents=True, exist_ok=True)
    table = output / "causal_system_table.tex"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")

    quality = {}
    sources = [freeze_path, run_path, bundle / "causal-analysis" / "systems.md"]
    for method in ("selected", "deshake", "identity"):
        path = bundle / "causal-analysis" / method / "per_video.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 2 or {row["category"] for row in rows} != {"Regular", "QuickRotation"}:
            raise SystemExit(f"Expected one quality row per clip: {path}")
        quality[method] = {
            row["category"]: {
                "hf_reduction_percent": float(row["independent_hf_reduction_percent"]),
                "fov_ratio_mean": float(row["fov_ratio_mean"]),
            }
            for row in rows
        }
        sources.append(path)
    provenance = {
        "bundle_name": bundle.name,
        "scope": "Two development clips; five whole-worker trials per condition; first encoded output per method and clip evaluated independently.",
        "timing_boundary": run["boundary"],
        "freeze_sha256": sha256(freeze_path),
        "run_manifest_sha256": sha256(run_path),
        "source_hashes_verified": True,
        "measurement_hashes_verified": True,
        "sources": {str(path.relative_to(bundle)): sha256(path) for path in sources},
        "generated": {table.name: sha256(table)},
        "quality": quality,
    }
    (output / "causal_run_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Verified {len(freeze['source_sha256'])} source and {len(run['artifact_sha256'])} measurement hashes; wrote {table}")


if __name__ == "__main__":
    main()
