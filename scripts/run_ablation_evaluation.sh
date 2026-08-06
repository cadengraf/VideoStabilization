#!/usr/bin/env bash
# Resumable one-factor-at-a-time ablation evaluation.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
MANIFEST="${MANIFEST:-results/desktop_benchmark_20260731_151557/motionstab-test.csv}"
RESULT_DIR="${RESULT_DIR:-results/ablation_evaluation_$(date +%Y%m%d_%H%M%S)}"
MAX_FRAMES="${MAX_FRAMES:-0}"
LIMIT="${LIMIT:-0}"
SPATIAL_STRIDE="${SPATIAL_STRIDE:-1}"

ABLATIONS=(
    full no_fb_check no_phase_fallback fixed_cutoff no_crop_projection
    single_feature_bucket estimator_256x144
)

mkdir -p "$RESULT_DIR/logs" "$RESULT_DIR/configs"
RESULT_DIR="$(cd "$RESULT_DIR" && pwd)"
MANIFEST="$(realpath "$MANIFEST")"

"$PYTHON_BIN" -m tools.make_ablation_configs configs/ablation_matrix.yaml \
    --output-dir "$RESULT_DIR/configs" \
    > "$RESULT_DIR/logs/generate_configs.log" 2>&1 || exit 1

for name in "${ABLATIONS[@]}"; do
    method_dir="$RESULT_DIR/$name"
    if [[ ! -f "$method_dir/manifest.csv.done" ]]; then
        "$PYTHON_BIN" -m tools.render_manifest "$MANIFEST" \
            --method jetsonstab --config "$RESULT_DIR/configs/$name.yaml" \
            --output-dir "$method_dir" --max-frames "$MAX_FRAMES" --limit "$LIMIT" \
            2>&1 | tee "$RESULT_DIR/logs/render_$name.log"
        [[ ${PIPESTATUS[0]} == 0 ]] && touch "$method_dir/manifest.csv.done" || exit 1
    fi
    if [[ ! -f "$method_dir/metrics/per_video.csv.done" ]]; then
        "$PYTHON_BIN" -m tools.paper_metrics "$method_dir/manifest.csv" \
            --method "$name" --output-dir "$method_dir/metrics" \
            --max-frames "$MAX_FRAMES" --limit "$LIMIT" \
            --spatial-stride "$SPATIAL_STRIDE" \
            2>&1 | tee "$RESULT_DIR/logs/metrics_$name.log"
        [[ ${PIPESTATUS[0]} == 0 ]] && touch "$method_dir/metrics/per_video.csv.done" || exit 1
    fi
done

comparison=()
for name in "${ABLATIONS[@]}"; do
    comparison+=(--result "$name=$RESULT_DIR/$name/metrics/per_video.csv")
done
"$PYTHON_BIN" -m tools.compare_paper_results "${comparison[@]}" \
    --baseline full --output-dir "$RESULT_DIR/comparison" \
    2>&1 | tee "$RESULT_DIR/logs/compare.log"

echo "Ablation evaluation finished: $RESULT_DIR"
