#!/usr/bin/env python3
"""Generate frozen full-config YAML files from an ablation matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import yaml

from jetson_stabilizer.config import load_config, config_dict


def deep_update(target, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", default="configs/ablation_matrix.yaml", nargs="?")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    matrix_path = Path(args.matrix).resolve()
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    base_path = Path(matrix["base"])
    if not base_path.is_absolute():
        base_path = (matrix_path.parent.parent / base_path).resolve()
    base = config_dict(load_config(base_path))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = {}
    for name, changes in matrix["ablations"].items():
        complete = deepcopy(base)
        deep_update(complete, changes or {})
        path = output_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(complete, sort_keys=False), encoding="utf-8")
        load_config(path)  # fail immediately if an ablation is invalid
        generated[name] = {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "changes": changes or {},
        }
    metadata = {
        "matrix": str(matrix_path),
        "matrix_sha256": hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
        "base": str(base_path),
        "base_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
        "generated": generated,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {len(generated)} configs in {output_dir}")


if __name__ == "__main__":
    main()
