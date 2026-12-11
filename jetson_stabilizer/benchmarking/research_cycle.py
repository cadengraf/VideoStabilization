"""Freeze source and run one declared development experiment from that source."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import cv2
import numpy as np
import yaml

from jetson_stabilizer.config import apply_overrides, config_dict, load_config

ROOT = Path(__file__).resolve().parents[2]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def freeze(config_path: Path, output: Path) -> None:
    config = config_dict(load_config(config_path))
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    paths = set()
    for folder in ("jetson_stabilizer", "configs", "tests"):
        paths.update(p for p in (ROOT / folder).rglob("*")
                     if p.is_file() and p.suffix in {".py", ".yaml", ".sh"})
    paths.update(ROOT.glob("*.py"))
    paths.update(ROOT.glob("*.yaml"))
    paths.update(ROOT / name for name in ("pyproject.toml", "Makefile"))
    for path in sorted(paths):
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    effective = output / "effective_config.yaml"
    effective.write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "opencv-build.txt").write_text(cv2.getBuildInformation())
    git = lambda *args: subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    )
    (output / "working-tree.patch").write_text(git("diff", "--binary"))
    hashes = {str(p.relative_to(source)): sha(p)
              for p in sorted(source.rglob("*")) if p.is_file()}
    write_json(output / "freeze.json", {
        "schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "commit_context": git("rev-parse", "HEAD").strip(),
        "working_tree_status": git("status", "--short"),
        "source_sha256": hashes, "effective_config_sha256": sha(effective),
        "patch_sha256": sha(output / "working-tree.patch"),
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "opencv": cv2.__version__, "numpy": np.__version__,
                        "pyyaml": yaml.__version__},
        "foreground_guard": config["foreground"]["enabled"],
        "evaluator_sha256": hashes[
            "jetson_stabilizer/benchmarking/paper/paper_metrics.py"],
        "scope": "Current working implementation; does not certify historical runs.",
    })
    verify(output)
    print(f"Frozen reference: {output}")


def verify(snapshot: Path) -> dict:
    record = json.loads((snapshot / "freeze.json").read_text())
    actual = {str(p.relative_to(snapshot / "source"))
              for p in (snapshot / "source").rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    if actual != set(record["source_sha256"]):
        raise ValueError("Snapshot source file inventory changed")
    for relative, expected in record["source_sha256"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid snapshot path: {relative}")
        if sha(snapshot / "source" / path) != expected:
            raise ValueError(f"Snapshot source changed: {relative}")
    for name, key in (("effective_config.yaml", "effective_config_sha256"),
                      ("working-tree.patch", "patch_sha256")):
        if sha(snapshot / name) != record[key]:
            raise ValueError(f"Snapshot artifact changed: {name}")
    return record


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def index(registry_path: Path, output: Path, inventory: Path) -> None:
    registry = json.loads(registry_path.read_text())
    lines = ["# Experiment index", "",
             "Generated from `experiment_registry.json`. Historical hypotheses and decisions "
             "are retrospective summaries, not new preregistrations. Missing source hashes "
             "are not reconstructed from a directory name or a matching configuration.", "",
             "| Experiment | Data / role | Hypothesis | Decision | Evidence |",
             "|---|---|---|---|---|"]
    for entry in registry:
        links = []
        for relative in entry["artifacts"]:
            path = ROOT / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            link = Path(os.path.relpath(path, output.parent)).as_posix()
            links.append(f"[{path.name}]({link})")
        lines.append("| " + " | ".join([
            entry["id"], entry["data_role"], entry["hypothesis"],
            entry["decision"], ", ".join(links),
        ]) + " |")
    lines += ["", "## Provenance and interpretation", ""]
    for entry in registry:
        lines.append(f"- **{entry['id']}:** {entry['provenance_note']}")
    output.write_text("\n".join(lines) + "\n")
    names = {"metadata.json", "request.json", "comparison.json", "decision.json",
             "promotion_gate.json", "freeze.json"}
    artifacts = []
    for path in sorted((ROOT / "results").rglob("*")):
        if path.name not in names or not path.is_file():
            continue
        value = json.loads(path.read_text())
        artifacts.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                          "recorded_provenance": {
                              k: v for k, v in value.items()
                              if "sha256" in k or k in {
                                  "commit", "commit_context", "foreground_guard",
                                  "status", "method", "overrides", "dataset"}}})
    inventory.parent.mkdir(parents=True, exist_ok=True)
    write_json(inventory, {"scope": "Saved metadata only; no rerendering or quality evaluation",
                           "registry_sha256": sha(registry_path),
                           "artifacts": artifacts})
    print(f"Indexed {len(registry)} decisions and {len(artifacts)} metadata artifacts")


def render_review(inputs: list[Path], labels: list[str], output: Path) -> None:
    """Make one synchronized H.264 video; refuse missing or shortened arms."""
    captures = [cv2.VideoCapture(str(p)) for p in inputs]
    try:
        counts = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in captures]
        rates = [c.get(cv2.CAP_PROP_FPS) for c in captures]
        if any(not c.isOpened() for c in captures) or min(counts) < 1:
            raise ValueError("Review input is unreadable")
        if len(set(counts)) != 1 or max(rates) - min(rates) > 0.01:
            raise ValueError("Review arms have mismatched frame counts or rates")
        height = round(384 * captures[0].get(cv2.CAP_PROP_FRAME_HEIGHT)
                       / captures[0].get(cv2.CAP_PROP_FRAME_WIDTH))
        height += height % 2
        output.parent.mkdir(parents=True, exist_ok=True)
        command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{384 * len(inputs)}x{height}", "-r", str(rates[0]),
                   "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
                   "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for _ in range(counts[0]):
                panels = []
                for capture, label in zip(captures, labels):
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError("Review arm ended before its declared frame count")
                    frame = cv2.resize(frame, (384, height), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(frame, (0, 0), (384, 26), (0, 0, 0), -1)
                    cv2.putText(frame, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                                0.43, (255, 255, 255), 1, cv2.LINE_AA)
                    panels.append(frame)
                process.stdin.write(np.hstack(panels).tobytes())
        finally:
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("Review encoding failed")
    finally:
        for capture in captures:
            capture.release()


def pilot(snapshot: Path, protocol_path: Path, output: Path) -> None:
    frozen = verify(snapshot)
    source = snapshot / "source"
    if ROOT != source:
        environment = dict(os.environ, PYTHONPATH=str(source))
        subprocess.run([sys.executable, "-m", "jetson_stabilizer.benchmarking.research_cycle",
                        "pilot", "--snapshot", str(snapshot), "--protocol", str(protocol_path),
                        "--output", str(output)], cwd=source, env=environment, check=True)
        return
    from jetson_stabilizer.benchmarking.paper.paper_metrics import EvaluatorConfig, evaluate_triplet
    from jetson_stabilizer.benchmarking.paper.render_manifest import render_jetsonstab
    from jetson_stabilizer.datasets import require_motionstab

    protocol = yaml.safe_load(protocol_path.read_text())
    dataset = require_motionstab()
    identifiers = protocol["clips"]
    if any(len(Path(name).parts) != 2 or Path(name).parts[0] not in dataset.categories
           or not Path(name).parts[1].isdigit() for name in identifiers):
        raise ValueError("Pilot accepts only declared MotionStab development clips")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(protocol_path, output / "protocol.yaml")
    config = load_config(snapshot / "effective_config.yaml")
    config.runtime.preview = False
    configs = {"baseline": config,
               "candidate": apply_overrides(deepcopy(config), protocol["overrides"])}
    sources = {name: dataset.root / (name + "-unstab.mp4") for name in identifiers}
    write_json(output / "request.json", {
        "status": "running", "snapshot": str(snapshot),
        "freeze_sha256": sha(snapshot / "freeze.json"),
        "protocol_sha256": sha(output / "protocol.yaml"),
        "evaluator_sha256": frozen["evaluator_sha256"],
        "input_sha256": {name: sha(path) for name, path in sources.items()},
        "effective_configs": {name: config_dict(value) for name, value in configs.items()},
        "scope": "Five selected development clips; no held-out or Jetson claim",
    })
    cv2.setNumThreads(config.runtime.cv_threads)
    records = []
    for identifier, input_path in sources.items():
        for arm, arm_config in configs.items():
            print(f"Rendering and scoring {identifier}: {arm}", flush=True)
            cv2.setRNGSeed(0)
            video = output / arm / f"{identifier}.mp4"
            stats = render_jetsonstab(input_path, video, arm_config, 0, "mp4v",
                                     foreground_guard=config.foreground.enabled)
            cv2.setRNGSeed(0)
            metrics = evaluate_triplet(input_path, video, None, EvaluatorConfig())
            for key in protocol["reported_metrics"]:
                if not np.isfinite(metrics[key]):
                    raise ValueError(f"Unusable pilot metric: {identifier}/{arm}/{key}")
            metrics = {key: None if isinstance(value, float) and not np.isfinite(value)
                       else value for key, value in metrics.items()}
            metrics.update(id=identifier, arm=arm, output=str(video),
                           processing_fps=stats[1], minimum_internal_valid_ratio=stats[2])
            records.append(metrics)
            write_json(output / "per_video.json", records)
    by_id = {(row["id"], row["arm"]): row for row in records}
    differences = {name: {
        key: by_id[name, "candidate"][key] - by_id[name, "baseline"][key]
        for key in protocol["reported_metrics"]
    } for name in identifiers}
    gates = protocol["gates"]
    rotation = [name for name in identifiers if name.startswith("QuickRotation/")]
    controls = [name for name in identifiers if name not in rotation]
    hf = "independent_hf_reduction_percent"
    checks = {
        "quickrotation_mean_gain": float(np.mean([differences[n][hf] for n in rotation]))
        >= gates["quickrotation_mean_hf_gain_points"],
        "control_mean_noninferiority": float(np.mean([differences[n][hf] for n in controls]))
        >= -gates["control_mean_hf_loss_points"],
        "per_clip_noninferiority": all(differences[n][hf] >= -gates["per_clip_hf_loss_points"]
                                        for n in identifiers),
        "distortion": all(differences[n]["distortion_score_min"] >= -gates["distortion_loss"]
                           for n in identifiers),
        "correlation": all(differences[n]["tile_correlation_mean"] >= -gates["correlation_loss"]
                            for n in identifiers),
        "retained_content": all(differences[n]["retained_source_area_mean"]
                                >= -gates["retained_source_area_loss"] for n in identifiers),
        "registration": all(by_id[n, arm]["temporal_registration_fraction_output"]
                            >= gates["minimum_registration_fraction"]
                            for n in identifiers for arm in configs),
        "source_validity": all(by_id[n, "candidate"]["minimum_internal_valid_ratio"]
                               >= gates["minimum_internal_valid_ratio"] for n in identifiers),
    }
    passed = all(checks.values())
    write_json(output / "decision.json", {
        "status": "numerical_screen_passed_review_pending" if passed else "rejected_in_pilot",
        "checks": checks, "paired_differences": differences,
        "scope": "Selected development clips; insufficient for deployment promotion",
        "human_playback_review": "pending", "jetson_validation": "not_run",
    })
    lines = ["# Adaptive Kalman pilot", "", protocol["hypothesis"], "",
             f"Decision: **{'numerical screen passed; human review pending' if passed else 'rejected in pilot'}**.",
             "One candidate, frozen criteria, complete clips. These are development observations.", "",
             "| Clip | Baseline HF % | Candidate HF % | Change (points) |", "|---|---:|---:|---:|"]
    for name in identifiers:
        lines.append(f"| {name} | {by_id[name, 'baseline'][hf]:.3f} | "
                     f"{by_id[name, 'candidate'][hf]:.3f} | {differences[name][hf]:+.3f} |")
    lines += ["", "## Declared checks", ""]
    lines += [f"- {name}: {'pass' if passed else 'fail'}" for name, passed in checks.items()]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    for name in rotation:
        render_review([sources[name], Path(by_id[name, "baseline"]["output"]),
                       Path(by_id[name, "candidate"]["output"])],
                      ["Input", "Reference 1.08", "Adaptive Kalman 1.08"],
                      output / "review" / (name.replace("/", "_") + ".mp4"))
    request = json.loads((output / "request.json").read_text())
    request["status"] = "complete"
    request["artifact_sha256"] = {
        str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "request.json"}
    write_json(output / "request.json", request)
    print((output / "report.md").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_args = sub.add_parser("freeze")
    freeze_args.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    freeze_args.add_argument("--output", required=True, type=Path)
    verify_args = sub.add_parser("verify")
    verify_args.add_argument("--snapshot", required=True, type=Path)
    index_args = sub.add_parser("index")
    index_args.add_argument("--registry", type=Path, default=ROOT / "docs/research/experiment_registry.json")
    index_args.add_argument("--output", type=Path, default=ROOT / "docs/research/EXPERIMENT_INDEX.md")
    index_args.add_argument("--inventory", type=Path, required=True)
    pilot_args = sub.add_parser("pilot")
    for name in ("snapshot", "protocol", "output"):
        pilot_args.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.config.resolve(), args.output.resolve())
    elif args.command == "verify":
        record = verify(args.snapshot.resolve())
        print(f"Verified {len(record['source_sha256'])} frozen source files")
    elif args.command == "index":
        index(args.registry.resolve(), args.output.resolve(), args.inventory.resolve())
    else:
        try:
            pilot(args.snapshot.resolve(), args.protocol.resolve(), args.output.resolve())
        except Exception as exc:
            request_path = args.output.resolve() / "request.json"
            if request_path.is_file():
                request = json.loads(request_path.read_text())
                if request.get("status") == "running":
                    request.update(status="failed", error=str(exc))
                    write_json(request_path, request)
            raise


if __name__ == "__main__":
    main()
