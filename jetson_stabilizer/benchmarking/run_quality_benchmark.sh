#!/usr/bin/env bash
# Internal paired-video quality runner. Public users invoke python3 benchmark.py.

set -Eeuo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
MANIFEST="${MANIFEST:?benchmark.py must provide MANIFEST}"
RESULT_DIR="${RESULT_DIR:?benchmark.py must provide RESULT_DIR}"
MAX_FRAMES="${MAX_FRAMES:-0}"
LIMIT="${LIMIT:-0}"
SPATIAL_STRIDE="${SPATIAL_STRIDE:-1}"
ESTIMATE_WIDTH="${ESTIMATE_WIDTH:-640}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-10000}"
PERMUTATION_SAMPLES="${PERMUTATION_SAMPLES:-100000}"
METHODS=(identity reference jetsonstab)
KINDS=(identity reference jetsonstab)
CONFIGS=("" "" configs/jetson_nano.yaml)

mkdir -p "$RESULT_DIR/logs"
RESULT_DIR="$(realpath "$RESULT_DIR")"
MANIFEST="$(realpath "$MANIFEST")"

for index in "${!METHODS[@]}"; do
    method="${METHODS[$index]}"
    kind="${KINDS[$index]}"
    config="${CONFIGS[$index]}"
    method_dir="$RESULT_DIR/$method"
    command=(
        "$PYTHON_BIN" -m jetson_stabilizer.benchmarking.render_manifest "$MANIFEST"
        --method "$kind" --output-dir "$method_dir"
        --max-frames "$MAX_FRAMES" --limit "$LIMIT"
    )
    [[ -z "$config" ]] || command+=(--config "$config")
    if [[ ! -f "$method_dir/manifest.csv.done" ]]; then
        "${command[@]}" 2>&1 | tee "$RESULT_DIR/logs/render-$method.log"
        touch "$method_dir/manifest.csv.done"
    fi
    if [[ ! -f "$method_dir/metrics/per_video.csv.done" ]]; then
        "$PYTHON_BIN" -m jetson_stabilizer.benchmarking.paper_metrics \
            "$method_dir/manifest.csv" --method "$method" \
            --output-dir "$method_dir/metrics" --max-frames "$MAX_FRAMES" \
            --limit "$LIMIT" --spatial-stride "$SPATIAL_STRIDE" \
            --estimate-width "$ESTIMATE_WIDTH" \
            2>&1 | tee "$RESULT_DIR/logs/metrics-$method.log"
        touch "$method_dir/metrics/per_video.csv.done"
    fi
done

comparison_args=(
    --result "identity=$RESULT_DIR/identity/metrics/per_video.csv"
    --result "reference=$RESULT_DIR/reference/metrics/per_video.csv"
    --result "jetsonstab=$RESULT_DIR/jetsonstab/metrics/per_video.csv"
)
shopt -s nullglob
for baseline_root in datasets/baselines/*; do
    [[ -d "$baseline_root" ]] || continue
    method="$(basename "$baseline_root")"
    method_dir="$RESULT_DIR/external-$method"
    if [[ ! -f "$method_dir/manifest.csv.done" ]]; then
        "$PYTHON_BIN" -m jetson_stabilizer.benchmarking.import_external_outputs \
            "$MANIFEST" "$baseline_root" --output-dir "$method_dir"
        touch "$method_dir/manifest.csv.done"
    fi
    if [[ ! -f "$method_dir/metrics/per_video.csv.done" ]]; then
        "$PYTHON_BIN" -m jetson_stabilizer.benchmarking.paper_metrics \
            "$method_dir/manifest.csv" --method "$method" \
            --output-dir "$method_dir/metrics" --max-frames "$MAX_FRAMES" \
            --limit "$LIMIT" --spatial-stride "$SPATIAL_STRIDE" \
            --estimate-width "$ESTIMATE_WIDTH"
        touch "$method_dir/metrics/per_video.csv.done"
    fi
    comparison_args+=(--result "$method=$method_dir/metrics/per_video.csv")
done

"$PYTHON_BIN" -m jetson_stabilizer.benchmarking.compare_paper_results \
    "${comparison_args[@]}" \
    --baseline identity --output-dir "$RESULT_DIR/comparison" \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --permutation-samples "$PERMUTATION_SAMPLES" \
    2>&1 | tee "$RESULT_DIR/logs/comparison.log"
printf 'manifest=%s\nstatus=complete\n' "$MANIFEST" >"$RESULT_DIR/status.txt"
echo "Quality benchmark complete: $RESULT_DIR"
