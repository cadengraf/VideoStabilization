"""Download, validate, and manifest the official DeepStab corpus."""

from __future__ import annotations

import csv

from jetson_stabilizer.datasets import DATASET_DIRECTORY, download_deepstab


def main() -> int:
    dataset = download_deepstab()
    manifest = DATASET_DIRECTORY / "DeepStab" / "manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("id", "input", "reference", "split", "category"),
        )
        writer.writeheader()
        for unstable, reference in dataset.pairs:
            writer.writerow(
                {
                    "id": f"DeepStab/{unstable.stem}",
                    "input": str(unstable),
                    "reference": str(reference),
                    "split": "heldout",
                    "category": "DeepStab",
                }
            )
    print(f"Ready: {len(dataset.pairs)} untouched DeepStab pairs")
    print(f"Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
