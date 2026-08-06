#!/usr/bin/env bash
# Unattended Jetson paper benchmark using one prerecorded video—never a camera.
#
# Usage:
#   bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4
#
# Common overrides:
#   REPEATS=5 MAX_FRAMES=1800 SOAK_MINUTES=30 \
#     bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if (($# != 1)); then
    echo "Usage: bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4" >&2
    exit 2
fi

INPUT_VIDEO="$(realpath "$1")"
if [[ ! -f "$INPUT_VIDEO" ]]; then
    echo "Input must be a prerecorded video file: $INPUT_VIDEO" >&2
    exit 2
fi

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

REPEATS="${REPEATS:-5}"
MAX_FRAMES="${MAX_FRAMES:-1800}"
WARMUP_FRAMES="${WARMUP_FRAMES:-300}"
SYNTHETIC_FRAMES="${SYNTHETIC_FRAMES:-500}"
SOAK_MINUTES="${SOAK_MINUTES:-30}"
SOAK_PROFILE="${SOAK_PROFILE:-nano}"
TEGRA_INTERVAL_MS="${TEGRA_INTERVAL_MS:-1000}"
RESULT_DIR="${RESULT_DIR:-results/jetson_paper_$(date +%Y%m%d_%H%M%S)}"
PROFILE_NAMES=(nano balanced orin_quality)
PROFILE_CONFIGS=(
    configs/jetson_nano.yaml
    configs/jetson_balanced.yaml
    configs/jetson_orin_quality.yaml
)

if ! [[ "$REPEATS" =~ ^[1-9][0-9]*$ && "$MAX_FRAMES" =~ ^[0-9]+$ && \
        "$WARMUP_FRAMES" =~ ^[1-9][0-9]*$ && "$SYNTHETIC_FRAMES" =~ ^[1-9][0-9]*$ && \
        "$SOAK_MINUTES" =~ ^[0-9]+$ ]]; then
    echo "Invalid numeric setting; check REPEATS, frame counts, and SOAK_MINUTES." >&2
    exit 2
fi

mkdir -p "$RESULT_DIR"/{logs,runtime,synthetic,views,soak}
RESULT_DIR="$(realpath "$RESULT_DIR")"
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

trap stop_telemetry EXIT
trap 'stop_telemetry; exit 130' INT TERM

echo "Results: $RESULT_DIR"
echo "Input: $INPUT_VIDEO"
echo "Python: $PYTHON_BIN"

"$PYTHON_BIN" -c "import cv2, numpy, yaml" || {
    echo "Missing dependency. Follow JETSON.md, then rerun." >&2
    exit 1
}

{
    echo "created=$(date --iso-8601=seconds)"
    echo "input=$INPUT_VIDEO"
    echo "input_sha256=$(sha256sum "$INPUT_VIDEO" | cut -d' ' -f1)"
    echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_dirty=$(if [[ -n $(git status --short 2>/dev/null) ]]; then echo yes; else echo no; fi)"
    echo "repeats=$REPEATS"
    echo "max_frames=$MAX_FRAMES"
    echo "soak_minutes=$SOAK_MINUTES"
    echo
    uname -a
    cat /etc/nv_tegra_release 2>/dev/null || true
    if command -v nvpmodel >/dev/null 2>&1; then nvpmodel -q || true; fi
    if command -v jetson_clocks >/dev/null 2>&1; then jetson_clocks --show || true; fi
    if command -v lscpu >/dev/null 2>&1; then lscpu || true; fi
    if command -v free >/dev/null 2>&1; then free -h || true; fi
    if command -v dpkg-query >/dev/null 2>&1; then
        dpkg-query -W nvidia-jetpack 'nvidia-l4t-*' 2>/dev/null || true
    fi
    echo
    sha256sum "${PROFILE_CONFIGS[@]}"
} >"$RESULT_DIR/system.txt" 2>&1

"$PYTHON_BIN" -m jetson_stabilizer --diagnose \
    2>&1 | tee "$RESULT_DIR/diagnostics.txt"
"$PYTHON_BIN" -m unittest discover -s tests -v \
    2>&1 | tee "$RESULT_DIR/logs/unit-tests.log"

for index in "${!PROFILE_NAMES[@]}"; do
    profile="${PROFILE_NAMES[$index]}"
    config="${PROFILE_CONFIGS[$index]}"
    runtime_dir="$RESULT_DIR/runtime/$profile"
    mkdir -p "$runtime_dir"

    "$PYTHON_BIN" -m tools.benchmark_synthetic \
        --config "$config" --frames "$SYNTHETIC_FRAMES" \
        --moving-foreground --check \
        --output-json "$RESULT_DIR/synthetic/$profile.json" \
        2>&1 | tee "$RESULT_DIR/logs/synthetic-$profile.log"

    "$PYTHON_BIN" -m jetson_stabilizer \
        --config "$config" --source "$INPUT_VIDEO" --backend file \
        --no-preview --max-frames "$WARMUP_FRAMES" \
        >"$RESULT_DIR/logs/warmup-$profile.log" 2>&1

    for ((run = 1; run <= REPEATS; run++)); do
        prefix="$runtime_dir/run-$run"
        start_telemetry "$prefix-tegrastats.log"
        if command -v /usr/bin/time >/dev/null 2>&1; then
            /usr/bin/time -v -o "$prefix-time.txt" \
                "$PYTHON_BIN" -m jetson_stabilizer \
                --config "$config" --source "$INPUT_VIDEO" --backend file \
                --no-preview --max-frames "$MAX_FRAMES" --metrics "$prefix.csv" \
                2>&1 | tee "$prefix.log"
        else
            "$PYTHON_BIN" -m jetson_stabilizer \
                --config "$config" --source "$INPUT_VIDEO" --backend file \
                --no-preview --max-frames "$MAX_FRAMES" --metrics "$prefix.csv" \
                2>&1 | tee "$prefix.log"
            echo "/usr/bin/time unavailable" >"$prefix-time.txt"
        fi
        stop_telemetry
        "$PYTHON_BIN" -m tools.summarize_metrics "$prefix.csv" \
            --input-video "$INPUT_VIDEO" --output-json "$prefix.json" \
            >"$prefix-summary.log"
    done

    "$PYTHON_BIN" -m tools.render_demo \
        --input "$INPUT_VIDEO" --config "$config" \
        --max-frames "$WARMUP_FRAMES" \
        --output-dir "$RESULT_DIR/views/$profile" \
        >"$RESULT_DIR/logs/view-$profile.log" 2>&1
done

if ((SOAK_MINUTES > 0)); then
    soak_config=""
    for index in "${!PROFILE_NAMES[@]}"; do
        if [[ "${PROFILE_NAMES[$index]}" == "$SOAK_PROFILE" ]]; then
            soak_config="${PROFILE_CONFIGS[$index]}"
        fi
    done
    if [[ -z "$soak_config" ]]; then
        echo "Unknown SOAK_PROFILE: $SOAK_PROFILE" >&2
        exit 2
    fi
    soak_deadline=$((SECONDS + SOAK_MINUTES * 60))
    soak_runs=0
    start_telemetry "$RESULT_DIR/soak/tegrastats.log"
    while ((SECONDS < soak_deadline)); do
        "$PYTHON_BIN" -m jetson_stabilizer \
            --config "$soak_config" --source "$INPUT_VIDEO" --backend file \
            --no-preview --max-frames 0 \
            >>"$RESULT_DIR/soak/runs.log" 2>&1
        ((soak_runs += 1))
    done
    stop_telemetry
    printf 'profile=%s\nminutes=%s\ncompleted_video_runs=%s\n' \
        "$SOAK_PROFILE" "$SOAK_MINUTES" "$soak_runs" \
        >"$RESULT_DIR/soak/summary.txt"
fi

"$PYTHON_BIN" -m tools.aggregate_jetson_results "$RESULT_DIR" \
    | tee "$RESULT_DIR/paper-summary.log"

{
    echo "result_dir=$RESULT_DIR"
    echo "completed=$(date --iso-8601=seconds)"
    echo "status=complete"
} >"$RESULT_DIR/status.txt"

echo "Complete. Copy this directory back to the desktop:"
echo "$RESULT_DIR"
echo "Paper table: $RESULT_DIR/paper-summary.md"
