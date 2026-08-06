#!/usr/bin/env bash
# Re-evaluate the crop-projection ablation with polygon-based source coverage.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
ABLATION_ROOT="${ABLATION_ROOT:-results/ablation_evaluation_full_20260805}"

for method in full no_crop_projection; do
    output="$ABLATION_ROOT/$method/geometric_coverage"
    mkdir -p "$output"
    if [[ ! -f "$output/per_video.csv.done" ]]; then
        "$PYTHON_BIN" -m tools.evaluate_geometric_coverage \
            "$ABLATION_ROOT/$method/manifest.csv" \
            --method "$method" --output-dir "$output" \
            --estimate-width 640 --spatial-stride 1 --fail-fast
        touch "$output/per_video.csv.done"
    fi
done

echo "Crop coverage evaluation finished."
