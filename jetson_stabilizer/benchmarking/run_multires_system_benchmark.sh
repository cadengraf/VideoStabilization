#!/usr/bin/env bash
# Controlled prerecorded 480p/720p/1080p Jetson systems benchmark.

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if (($# != 1)) || [[ ! -f "$1" ]]; then
    echo "System benchmark requires one existing prerecorded video." >&2
    exit 2
fi

INPUT_VIDEO="$(realpath "$1")"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
RESULT_DIR="${RESULT_DIR:-results/system_$(date +%Y%m%d_%H%M%S)}"
REPEATS="${REPEATS:-5}"
MAX_FRAMES="${MAX_FRAMES:-1800}"
WARMUP_FRAMES="${WARMUP_FRAMES:-120}"
IDLE_SECONDS="${IDLE_SECONDS:-60}"
SOAK_MINUTES="${SOAK_MINUTES:-30}"
TEGRA_INTERVAL_MS="${TEGRA_INTERVAL_MS:-1000}"
CONFIG="${CONFIG:-configs/jetson_risk_aware.yaml}"
PROFILE_LABEL="${PROFILE_LABEL:-risk}"

if ! [[ "$REPEATS" =~ ^[1-9][0-9]*$ && "$MAX_FRAMES" =~ ^[0-9]+$ && \
        "$WARMUP_FRAMES" =~ ^[1-9][0-9]*$ && "$IDLE_SECONDS" =~ ^[0-9]+$ && \
        "$SOAK_MINUTES" =~ ^[0-9]+$ ]]; then
    echo "Invalid systems benchmark numeric setting." >&2
    exit 2
fi

mkdir -p "$RESULT_DIR"/{logs,runtime,soak,workloads}
RESULT_DIR="$(realpath "$RESULT_DIR")"
TEMP_OUTPUT="$(mktemp --suffix=.mp4)"
TEGRASTATS_PID=""

stop_telemetry() {
    if [[ -n "$TEGRASTATS_PID" ]]; then
        kill "$TEGRASTATS_PID" 2>/dev/null || true
        wait "$TEGRASTATS_PID" 2>/dev/null || true
        TEGRASTATS_PID=""
    fi
}

start_telemetry() {
    local output_file="$1"
    stop_telemetry
    if command -v tegrastats >/dev/null 2>&1; then
        tegrastats --interval "$TEGRA_INTERVAL_MS" >"$output_file" 2>&1 &
        TEGRASTATS_PID=$!
    else
        echo "tegrastats unavailable" >"$output_file"
    fi
}

cleanup() {
    stop_telemetry
    rm -f -- "$TEMP_OUTPUT"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

"$PYTHON_BIN" -m jetson_stabilizer.benchmarking.prepare_system_workloads \
    "$INPUT_VIDEO" --output-dir "$RESULT_DIR/workloads"

{
    echo "created=$(date --iso-8601=seconds)"
    echo "input=$INPUT_VIDEO"
    echo "input_sha256=$(sha256sum "$INPUT_VIDEO" | cut -d' ' -f1)"
    echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_dirty=$(if [[ -n $(git status --short 2>/dev/null) ]]; then echo yes; else echo no; fi)"
    echo "repeats=$REPEATS"
    echo "max_frames=$MAX_FRAMES"
    echo "idle_seconds=$IDLE_SECONDS"
    echo "soak_minutes=$SOAK_MINUTES"
    echo "workload_note=controlled upscale from one real MotionStab clip"
    uname -a
    cat /etc/nv_tegra_release 2>/dev/null || true
    if command -v nvpmodel >/dev/null 2>&1; then nvpmodel -q || true; fi
    if command -v jetson_clocks >/dev/null 2>&1; then jetson_clocks --show || true; fi
    sha256sum "$CONFIG"
} >"$RESULT_DIR/system.txt" 2>&1

"$PYTHON_BIN" -m jetson_stabilizer --diagnose >"$RESULT_DIR/diagnostics.txt" 2>&1

if ((IDLE_SECONDS > 0)); then
    echo "Recording a ${IDLE_SECONDS}-second idle-power baseline..."
    start_telemetry "$RESULT_DIR/idle-tegrastats.log"
    sleep "$IDLE_SECONDS"
    stop_telemetry
fi

for workload in "$RESULT_DIR"/workloads/{480p,720p,1080p}.mp4; do
    label="$(basename "$workload" .mp4)"
    for mode in algorithm encoded; do
        profile="${PROFILE_LABEL}-${label}-${mode}"
        runtime_dir="$RESULT_DIR/runtime/$profile"
        mkdir -p "$runtime_dir"
        output_args=()
        if [[ "$mode" == encoded ]]; then
            output_args=(--output "$TEMP_OUTPUT")
        fi

        "$PYTHON_BIN" -m jetson_stabilizer \
            --config "$CONFIG" --source "$workload" --backend file \
            --no-preview --max-frames "$WARMUP_FRAMES" "${output_args[@]}" \
            >"$RESULT_DIR/logs/warmup-$profile.log" 2>&1

        for ((run = 1; run <= REPEATS; run++)); do
            prefix="$runtime_dir/run-$run"
            start_telemetry "$prefix-tegrastats.log"
            "$PYTHON_BIN" -m jetson_stabilizer.benchmarking.measure_process \
                --output "$prefix-time.txt" -- \
                "$PYTHON_BIN" -m jetson_stabilizer \
                --config "$CONFIG" --source "$workload" --backend file \
                --no-preview --max-frames "$MAX_FRAMES" --metrics "$prefix.csv" \
                "${output_args[@]}" 2>&1 | tee "$prefix.log"
            stop_telemetry
            "$PYTHON_BIN" -m jetson_stabilizer.benchmarking.summarize_metrics \
                "$prefix.csv" --input-video "$workload" --output-json "$prefix.json" \
                >"$prefix-summary.log"
        done
    done
done

if ((SOAK_MINUTES > 0)); then
    soak_deadline=$((SECONDS + SOAK_MINUTES * 60))
    soak_runs=0
    start_telemetry "$RESULT_DIR/soak/tegrastats.log"
    while ((SECONDS < soak_deadline)); do
        "$PYTHON_BIN" -m jetson_stabilizer \
            --config "$CONFIG" --source "$RESULT_DIR/workloads/720p.mp4" \
            --backend file --no-preview --max-frames 0 --output "$TEMP_OUTPUT" \
            >>"$RESULT_DIR/soak/runs.log" 2>&1
        ((soak_runs += 1))
    done
    stop_telemetry
    printf 'profile=%s-720p-encoded\nminutes=%s\ncompleted_video_runs=%s\n' \
        "$PROFILE_LABEL" "$SOAK_MINUTES" "$soak_runs" \
        >"$RESULT_DIR/soak/summary.txt"
fi

"$PYTHON_BIN" -m jetson_stabilizer.benchmarking.aggregate_jetson_results "$RESULT_DIR" \
    | tee "$RESULT_DIR/paper-summary.log"
printf 'result_dir=%s\ncompleted=%s\nstatus=complete\n' \
    "$RESULT_DIR" "$(date --iso-8601=seconds)" >"$RESULT_DIR/status.txt"
echo "Systems benchmark complete: $RESULT_DIR"
