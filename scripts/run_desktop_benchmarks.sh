#!/usr/bin/env bash
# Run the complete desktop benchmark suite and keep every raw artifact.
#
# Basic usage:
#   bash scripts/run_desktop_benchmarks.sh
#
# Resume an interrupted run by reusing its output directory:
#   RESULT_DIR=results/desktop_benchmark_20260731_120000 \
#     bash scripts/run_desktop_benchmarks.sh
#
# Useful overrides:
#   DATASET_ROOT=/path/to/MotionStab/MotionStab
#   SYNTHETIC_FRAMES=1000
#   RUNTIME_REPEATS=3
#   RUNTIME_MAX_FRAMES=1800       # 0 means the complete video
#   DATASET_MAX_FRAMES=0          # 0 means every frame of every video
#   RUN_ENCODE=1                  # 0 skips encode-inclusive measurements
#   RUN_SYNTHETIC=1 RUN_RUNTIME=1 RUN_DATASET=1

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
else
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi

DATASET_ROOT="${DATASET_ROOT:-/home/megrad/Downloads/MotionStab/MotionStab}"
RUNTIME_INPUT="${RUNTIME_INPUT:-$DATASET_ROOT/Regular/0-unstab.mp4}"
SYNTHETIC_FRAMES="${SYNTHETIC_FRAMES:-1000}"
RUNTIME_REPEATS="${RUNTIME_REPEATS:-3}"
RUNTIME_MAX_FRAMES="${RUNTIME_MAX_FRAMES:-1800}"
DATASET_MAX_FRAMES="${DATASET_MAX_FRAMES:-0}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-2000}"
RUN_ENCODE="${RUN_ENCODE:-1}"
RUN_SYNTHETIC="${RUN_SYNTHETIC:-1}"
RUN_RUNTIME="${RUN_RUNTIME:-1}"
RUN_DATASET="${RUN_DATASET:-1}"
RESULT_DIR="${RESULT_DIR:-results/desktop_benchmark_$(date +%Y%m%d_%H%M%S)}"

CONFIG_NAMES=(balanced nano orin_quality)
CONFIG_PATHS=(
    configs/jetson_balanced.yaml
    configs/jetson_nano.yaml
    configs/jetson_orin_quality.yaml
)

mkdir -p "$RESULT_DIR/logs" "$RESULT_DIR/runtime" "$RESULT_DIR/dataset"
RESULT_DIR="$(cd "$RESULT_DIR" && pwd)"
MANIFEST="$RESULT_DIR/motionstab-test.csv"
FAILURES=()
LAST_RUN_OK=1

write_status() {
    local status_file="$RESULT_DIR/status.txt"
    {
        echo "result_dir=$RESULT_DIR"
        echo "updated=$(date --iso-8601=seconds)"
        echo "failures=${#FAILURES[@]}"
        if ((${#FAILURES[@]})); then
            printf 'failed_step=%s\n' "${FAILURES[@]}"
        fi
    } >"$status_file"
}

trap 'write_status' EXIT
trap 'echo "Interrupted; partial results remain in $RESULT_DIR"; exit 130' INT TERM

run_logged() {
    local name="$1"
    shift
    echo
    echo "[$(date +%H:%M:%S)] $name"
    if "$@" 2>&1 | tee "$RESULT_DIR/logs/$name.log"; then
        LAST_RUN_OK=1
        return 0
    else
        local exit_code=$?
        LAST_RUN_OK=0
        echo "FAILED ($exit_code): $name" | tee -a "$RESULT_DIR/logs/failures.log"
        FAILURES+=("$name")
        return 0
    fi
}

echo "Results: $RESULT_DIR"
echo "Python: $PYTHON_BIN"
echo "Dataset: $DATASET_ROOT"
echo "Runtime input: $RUNTIME_INPUT"

{
    echo "created=$(date --iso-8601=seconds)"
    echo "repo=$REPO_ROOT"
    echo "python=$PYTHON_BIN"
    echo "dataset_root=$DATASET_ROOT"
    echo "runtime_input=$RUNTIME_INPUT"
    echo "synthetic_frames=$SYNTHETIC_FRAMES"
    echo "runtime_repeats=$RUNTIME_REPEATS"
    echo "runtime_max_frames=$RUNTIME_MAX_FRAMES"
    echo "dataset_max_frames=$DATASET_MAX_FRAMES"
    echo "run_encode=$RUN_ENCODE"
    echo "run_synthetic=$RUN_SYNTHETIC"
    echo "run_runtime=$RUN_RUNTIME"
    echo "run_dataset=$RUN_DATASET"
    echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_branch=$(git branch --show-current 2>/dev/null || echo unknown)"
    echo
    echo "git_status:"
    git status --short 2>/dev/null || true
    echo
    echo "uname:"
    uname -a
    echo
    echo "lscpu:"
    lscpu 2>/dev/null || true
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo
        echo "nvidia-smi:"
        nvidia-smi
    fi
} >"$RESULT_DIR/system.txt"

run_logged diagnostics "$PYTHON_BIN" -m jetson_stabilizer --diagnose
run_logged unit_tests "$PYTHON_BIN" -m unittest discover -s tests -v

if [[ "$RUN_SYNTHETIC" == "1" ]]; then
    for index in "${!CONFIG_NAMES[@]}"; do
        name="${CONFIG_NAMES[$index]}"
        config="${CONFIG_PATHS[$index]}"

        clean_json="$RESULT_DIR/synthetic-${name}-clean.json"
        if [[ ! -f "$clean_json.done" ]]; then
            run_logged "synthetic_${name}_clean" \
                "$PYTHON_BIN" -m tools.benchmark_synthetic \
                --config "$config" \
                --frames "$SYNTHETIC_FRAMES" \
                --check \
                --output-json "$clean_json"
            if [[ "$LAST_RUN_OK" == "1" ]]; then
                touch "$clean_json.done"
            fi
        else
            echo "Skipping completed synthetic result: $clean_json"
        fi

        foreground_json="$RESULT_DIR/synthetic-${name}-foreground.json"
        if [[ ! -f "$foreground_json.done" ]]; then
            run_logged "synthetic_${name}_foreground" \
                "$PYTHON_BIN" -m tools.benchmark_synthetic \
                --config "$config" \
                --frames "$SYNTHETIC_FRAMES" \
                --moving-foreground \
                --check \
                --output-json "$foreground_json"
            if [[ "$LAST_RUN_OK" == "1" ]]; then
                touch "$foreground_json.done"
            fi
        else
            echo "Skipping completed synthetic result: $foreground_json"
        fi
    done
fi

if [[ "$RUN_RUNTIME" != "1" ]]; then
    echo "Skipping runtime benchmarks (RUN_RUNTIME=$RUN_RUNTIME)."
elif [[ ! -f "$RUNTIME_INPUT" ]]; then
    echo "Runtime input does not exist: $RUNTIME_INPUT" | tee -a "$RESULT_DIR/logs/failures.log"
    FAILURES+=("runtime_input_missing")
    VIDEO_WIDTH=640
    VIDEO_HEIGHT=480
else
    read -r VIDEO_WIDTH VIDEO_HEIGHT < <(
        "$PYTHON_BIN" -c \
            'import cv2, sys; c=cv2.VideoCapture(sys.argv[1]); print(int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))); c.release()' \
            "$RUNTIME_INPUT"
    )

    echo "Runtime dimensions: ${VIDEO_WIDTH}x${VIDEO_HEIGHT}"

    for index in "${!CONFIG_NAMES[@]}"; do
        name="${CONFIG_NAMES[$index]}"
        config="${CONFIG_PATHS[$index]}"

        run_logged "runtime_${name}_warmup" \
            "$PYTHON_BIN" -m jetson_stabilizer \
            --config "$config" \
            --source "$RUNTIME_INPUT" --backend file \
            --no-preview --max-frames 300

        for ((run = 1; run <= RUNTIME_REPEATS; run++)); do
            metrics="$RESULT_DIR/runtime/${name}-run-${run}.csv"
            summary="$RESULT_DIR/runtime/${name}-run-${run}.json"
            if [[ ! -f "$metrics.done" ]]; then
                run_logged "runtime_${name}_run_${run}" \
                    "$PYTHON_BIN" -m jetson_stabilizer \
                    --config "$config" \
                    --source "$RUNTIME_INPUT" --backend file \
                    --no-preview --max-frames "$RUNTIME_MAX_FRAMES" \
                    --metrics "$metrics"
                if [[ "$LAST_RUN_OK" == "1" ]]; then
                    touch "$metrics.done"
                fi
            else
                echo "Skipping completed runtime metrics: $metrics"
            fi
            if [[ -f "$metrics.done" && ! -f "$summary.done" ]]; then
                run_logged "runtime_${name}_summary_${run}" \
                    "$PYTHON_BIN" -m tools.summarize_metrics "$metrics" \
                    --width "$VIDEO_WIDTH" --height "$VIDEO_HEIGHT" \
                    --output-json "$summary"
                if [[ "$LAST_RUN_OK" == "1" ]]; then
                    touch "$summary.done"
                fi
            fi
        done

        if [[ "$RUN_ENCODE" == "1" ]]; then
            encode_metrics="$RESULT_DIR/runtime/${name}-encode.csv"
            encode_summary="$RESULT_DIR/runtime/${name}-encode.json"
            encode_video="$RESULT_DIR/runtime/${name}-encoded.mp4"
            if [[ ! -f "$encode_metrics.done" ]]; then
                run_logged "runtime_${name}_encode" \
                    "$PYTHON_BIN" -m jetson_stabilizer \
                    --config "$config" \
                    --source "$RUNTIME_INPUT" --backend file \
                    --no-preview --max-frames "$RUNTIME_MAX_FRAMES" \
                    --output "$encode_video" --metrics "$encode_metrics"
                if [[ "$LAST_RUN_OK" == "1" ]]; then
                    touch "$encode_metrics.done"
                fi
            fi
            if [[ -f "$encode_metrics.done" && ! -f "$encode_summary.done" ]]; then
                run_logged "runtime_${name}_encode_summary" \
                    "$PYTHON_BIN" -m tools.summarize_metrics "$encode_metrics" \
                    --width "$VIDEO_WIDTH" --height "$VIDEO_HEIGHT" \
                    --output-json "$encode_summary"
                if [[ "$LAST_RUN_OK" == "1" ]]; then
                    touch "$encode_summary.done"
                fi
            fi
        fi
    done
fi

if [[ "$RUN_DATASET" != "1" ]]; then
    echo "Skipping dataset benchmarks (RUN_DATASET=$RUN_DATASET)."
elif [[ ! -d "$DATASET_ROOT" ]]; then
    echo "Dataset root does not exist: $DATASET_ROOT" | tee -a "$RESULT_DIR/logs/failures.log"
    FAILURES+=("dataset_root_missing")
else
    if [[ ! -f "$MANIFEST.done" ]]; then
        run_logged build_manifest \
            "$PYTHON_BIN" -m tools.build_manifest "$DATASET_ROOT" \
            --pattern '*-unstab.mp4' \
            --split test \
            --output "$MANIFEST"
        if [[ "$LAST_RUN_OK" == "1" ]]; then
            touch "$MANIFEST.done"
        fi
    else
        echo "Skipping completed manifest: $MANIFEST"
    fi

    if [[ -f "$MANIFEST.done" ]]; then
        for index in "${!CONFIG_NAMES[@]}"; do
            name="${CONFIG_NAMES[$index]}"
            config="${CONFIG_PATHS[$index]}"
            dataset_output="$RESULT_DIR/dataset/$name"
            if [[ ! -f "$dataset_output/summary.json.done" ]]; then
                run_logged "dataset_${name}" \
                    "$PYTHON_BIN" -m tools.evaluate_manifest "$MANIFEST" \
                    --config "$config" \
                    --split test \
                    --max-frames "$DATASET_MAX_FRAMES" \
                    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
                    --output-dir "$dataset_output"
                if [[ "$LAST_RUN_OK" == "1" ]]; then
                    touch "$dataset_output/summary.json.done"
                fi
            else
                echo "Skipping completed dataset evaluation: $dataset_output"
            fi
        done
    fi
fi

write_status
echo
echo "Benchmark suite finished."
echo "Results: $RESULT_DIR"
if ((${#FAILURES[@]})); then
    echo "Completed with ${#FAILURES[@]} failed step(s): ${FAILURES[*]}"
    exit 1
fi
echo "All steps completed successfully."
