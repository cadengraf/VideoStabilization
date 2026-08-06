#!/usr/bin/env bash
# Resumable publication-metric evaluation over every video in a manifest.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
else
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi

MANIFEST="${MANIFEST:-results/desktop_benchmark_20260731_151557/motionstab-test.csv}"
RESULT_DIR="${RESULT_DIR:-results/paper_evaluation_$(date +%Y%m%d_%H%M%S)}"
MAX_FRAMES="${MAX_FRAMES:-0}"
LIMIT="${LIMIT:-0}"
SPATIAL_STRIDE="${SPATIAL_STRIDE:-1}"
ESTIMATE_WIDTH="${ESTIMATE_WIDTH:-640}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-10000}"
PERMUTATION_SAMPLES="${PERMUTATION_SAMPLES:-100000}"

METHOD_LABELS=(identity reference legacy tinystab_v6 nano balanced orin_quality)
METHOD_KINDS=(identity reference legacy tinystab jetsonstab jetsonstab jetsonstab)
METHOD_CONFIGS=(
    ""
    ""
    opencv_methods/jetson_fast_config.yaml
    ""
    configs/jetson_nano.yaml
    configs/jetson_balanced.yaml
    configs/jetson_orin_quality.yaml
)

mkdir -p "$RESULT_DIR/logs"
RESULT_DIR="$(cd "$RESULT_DIR" && pwd)"
MANIFEST="$(realpath "$MANIFEST")"
FAILURES=()
LAST_RUN_OK=1

run_logged() {
    local name="$1"
    shift
    echo "[$(date +%H:%M:%S)] $name"
    if "$@" 2>&1 | tee "$RESULT_DIR/logs/$name.log"; then
        LAST_RUN_OK=1
    else
        LAST_RUN_OK=0
        FAILURES+=("$name")
        echo "FAILED: $name" | tee -a "$RESULT_DIR/logs/failures.log"
    fi
}

echo "Results: $RESULT_DIR"
echo "Manifest: $MANIFEST"

for index in "${!METHOD_LABELS[@]}"; do
    label="${METHOD_LABELS[$index]}"
    kind="${METHOD_KINDS[$index]}"
    config="${METHOD_CONFIGS[$index]}"
    method_dir="$RESULT_DIR/$label"
    render_marker="$method_dir/manifest.csv.done"
    metric_marker="$method_dir/metrics/per_video.csv.done"
    if [[ ! -f "$render_marker" ]]; then
        command=(
            "$PYTHON_BIN" -m tools.render_manifest "$MANIFEST"
            --method "$kind" --output-dir "$method_dir"
            --max-frames "$MAX_FRAMES" --limit "$LIMIT"
        )
        if [[ -n "$config" ]]; then
            command+=(--config "$config")
        fi
        if [[ "$kind" == "tinystab" ]]; then
            command+=(
                --weights TinyStab/checkpoints/tinystab_real_motion_v6_mixed_data.pt
                --device cpu
            )
        fi
        run_logged "render_$label" "${command[@]}"
        if [[ "$LAST_RUN_OK" == 1 ]]; then
            touch "$render_marker"
        fi
    fi
    if [[ -f "$render_marker" && ! -f "$metric_marker" ]]; then
        run_logged "metrics_$label" \
            "$PYTHON_BIN" -m tools.paper_metrics "$method_dir/manifest.csv" \
            --method "$label" --output-dir "$method_dir/metrics" \
            --max-frames "$MAX_FRAMES" --limit "$LIMIT" \
            --spatial-stride "$SPATIAL_STRIDE" \
            --estimate-width "$ESTIMATE_WIDTH"
        if [[ "$LAST_RUN_OK" == 1 ]]; then
            touch "$metric_marker"
        fi
    fi
done

comparison_args=()
for label in "${METHOD_LABELS[@]}"; do
    metrics="$RESULT_DIR/$label/metrics/per_video.csv"
    if [[ -f "$metrics.done" ]]; then
        comparison_args+=(--result "$label=$metrics")
    fi
done

if ((${#comparison_args[@]} >= 4)); then
    run_logged compare_methods \
        "$PYTHON_BIN" -m tools.compare_paper_results \
        "${comparison_args[@]}" --baseline identity \
        --output-dir "$RESULT_DIR/comparison" \
        --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
        --permutation-samples "$PERMUTATION_SAMPLES"
fi

{
    echo "result_dir=$RESULT_DIR"
    echo "manifest=$MANIFEST"
    echo "failures=${#FAILURES[@]}"
    printf 'failed_step=%s\n' "${FAILURES[@]}"
} > "$RESULT_DIR/status.txt"

if ((${#FAILURES[@]})); then
    echo "Completed with failures: ${FAILURES[*]}"
    exit 1
fi
echo "Paper evaluation finished successfully: $RESULT_DIR"
