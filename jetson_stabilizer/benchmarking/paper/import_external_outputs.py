"""Import official external-method outputs into the common evaluation manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import cv2

from jetson_stabilizer.benchmarking.paper.render_manifest import FIELDS, resolve


METHOD_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
PROVENANCE_FIELDS = {"paper", "source", "version", "runner", "parameters"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("method_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def validate_method_directory(method_dir: Path) -> tuple[str, dict[str, object]]:
    method = method_dir.name
    if not METHOD_PATTERN.fullmatch(method):
        raise ValueError(f"Invalid external method directory name: {method!r}")
    provenance_path = method_dir / "provenance.json"
    if not provenance_path.is_file():
        raise ValueError(f"Missing required provenance file: {provenance_path}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    missing = PROVENANCE_FIELDS - set(provenance)
    if missing:
        raise ValueError(f"Missing provenance keys: {', '.join(sorted(missing))}")
    return method, provenance


def video_signature(path: Path) -> dict[str, object] | None:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None
    signature = {
        "frames": int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
        "width": int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "height": int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
    }
    capture.release()
    return signature if signature["frames"] else None


def import_outputs(manifest: Path, method_dir: Path, output_dir: Path) -> Path:
    manifest = manifest.resolve()
    method_dir = method_dir.resolve()
    output_dir = output_dir.resolve()
    method, provenance = validate_method_directory(method_dir)
    with manifest.open(newline="", encoding="utf-8") as manifest_file:
        entries = list(csv.DictReader(manifest_file))
    if not entries:
        raise ValueError(f"Manifest has no rows: {manifest}")

    rows: list[dict[str, object]] = []
    artifacts: list[dict[str, object]] = []
    failures = 0
    for entry in entries:
        output = method_dir / Path(entry["id"]).with_suffix(".mp4")
        source = resolve(entry["input"], manifest.parent)
        source_signature = video_signature(source)
        output_signature = video_signature(output)
        error = ""
        if source_signature is None:
            error = "missing or unreadable source video"
        elif output_signature is None:
            error = "missing or unreadable official output"
        elif any(
            output_signature[key] != source_signature[key]
            for key in ("frames", "width", "height")
        ):
            error = (
                "output geometry/frame count differs from source: "
                f"source={source_signature}, output={output_signature}"
            )
        elif abs(float(output_signature["fps"]) - float(source_signature["fps"])) > max(
            0.05, 0.005 * float(source_signature["fps"])
        ):
            error = (
                "output frame rate differs from source: "
                f"{output_signature['fps']} versus {source_signature['fps']}"
            )
        status = "failed" if error else "ok"
        failures += int(status == "failed")
        frames = int(output_signature["frames"]) if output_signature else 0
        rows.append(
            {
                "id": entry["id"],
                "input": str(source),
                "output": str(output),
                "reference": str(resolve(entry["reference"], manifest.parent))
                if entry.get("reference") else "",
                "split": entry["split"],
                "category": entry["category"],
                "method": method,
                "status": status,
                "error": error,
                "frames": frames,
                "processing_fps": "",
            }
        )
        if status == "ok":
            artifacts.append(
                {
                    "id": entry["id"],
                    "path": str(output),
                    "sha256": file_sha256(output),
                    **(output_signature or {}),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_manifest = output_dir / "manifest.csv"
    with output_manifest.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "method": method,
        "provenance": provenance,
        "source_manifest": str(manifest),
        "source_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "method_directory": str(method_dir),
        "videos": len(rows),
        "failures": failures,
        "artifacts": artifacts,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    if failures:
        raise ValueError(
            f"{failures}/{len(rows)} official outputs are missing or unreadable for {method}"
        )
    return output_manifest


def main() -> int:
    args = parse_args()
    output = import_outputs(args.manifest, args.method_dir, args.output_dir)
    print(f"Imported official outputs: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
