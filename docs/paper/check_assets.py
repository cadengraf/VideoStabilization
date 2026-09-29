"""Check saved manuscript assets against recorded provenance without rerunning studies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parent
GENERATED = PAPER / "generated"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    final = json.loads((GENERATED / "final_provenance.json").read_text())
    checked = 0
    for name, record in final["generated_sources"].items():
        source = Path(record["path"])
        target = GENERATED / name
        if not source.is_file() or digest(source) != record["sha256"]:
            raise SystemExit(f"Saved source changed or missing: {source}")
        if not target.is_file() or digest(target) != record["sha256"]:
            raise SystemExit(f"Manuscript asset changed or missing: {target}")
        checked += 1
    for provenance_name in ("causal_run_provenance.json", "frozen_run_provenance.json"):
        record = json.loads((GENERATED / provenance_name).read_text())
        for name, expected in record["generated"].items():
            target = GENERATED / name
            if not target.is_file() or digest(target) != expected:
                raise SystemExit(f"Manuscript asset changed or missing: {target}")
            checked += 1
    paired = json.loads((GENERATED / "paired_quality_provenance.json").read_text())
    target = GENERATED / "paired_quality.pdf"
    if not target.is_file() or digest(target) != paired["figure_sha256"][target.name]:
        raise SystemExit(f"Manuscript asset changed or missing: {target}")
    checked += 1
    for needed in ("main.tex", "references.bib", "svjour3.cls"):
        if not (PAPER / needed).is_file():
            raise SystemExit(f"Manuscript source missing: {PAPER / needed}")
    print(f"Verified {checked} saved manuscript assets; no experiment was rerun")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
