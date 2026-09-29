"""File hashing and validation for immutable benchmark bundles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def verify(bundle: Path) -> None:
    manifest = json.loads((bundle / "freeze.json").read_text())
    for name, expected in manifest["source_sha256"].items():
        path = bundle / "source" / name
        if not path.is_file() or sha(path) != expected:
            raise SystemExit(
                f"Frozen source changed or missing: {name}; prepare a new bundle."
            )
