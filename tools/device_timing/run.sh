#!/usr/bin/env bash
# Runs ON THE DEVICE (Jetson or Raspberry Pi) inside the unpacked bundle.
# Usage: ./run.sh            (auto-detects Jetson / low-memory Pi)
# Writes out/<host>_<time>/{host.txt,timing.jsonl,summary.md[,tegrastats.log]}.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="out/$(hostname)_$STAMP"
mkdir -p "$OUT"

echo "== checking Python packages"
if ! $PY -c "import cv2, numpy, yaml" 2>/dev/null; then
  echo "Missing Python packages. Install, then re-run ./run.sh:"
  echo "  Jetson (JetPack has OpenCV):  sudo apt install -y python3-yaml python3-numpy"
  echo "  Raspberry Pi OS:              sudo apt install -y python3-opencv python3-yaml python3-numpy"
  $PY -c "import cv2" 2>/dev/null || echo "  (cv2 missing)"
  $PY -c "import numpy" 2>/dev/null || echo "  (numpy missing)"
  $PY -c "import yaml" 2>/dev/null || echo "  (yaml missing)"
  exit 1
fi

MEM_KB=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
IS_JETSON=0; [ -f /etc/nv_tegra_release ] && IS_JETSON=1
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; uname -a
  echo "cores: $(nproc)"; echo "mem_kb: $MEM_KB"
  [ -r /proc/device-tree/model ] && echo "model: $(tr -d '\0' < /proc/device-tree/model)"
  [ $IS_JETSON = 1 ] && { echo "tegra: $(head -1 /etc/nv_tegra_release)"; nvpmodel -q 2>/dev/null || sudo -n nvpmodel -q 2>/dev/null; }
  command -v vcgencmd >/dev/null && { vcgencmd measure_clock arm; vcgencmd measure_temp; vcgencmd get_throttled; }
  $PY -c "import cv2, numpy, sys; print('python', sys.version.split()[0]); print('opencv', cv2.__version__); print('numpy', numpy.__version__); print('cv2 threads', cv2.getNumThreads())"
} > "$OUT/host.txt" 2>&1
cat "$OUT/host.txt"

PROFILES="--profile jetson --profile zero_delay_wide --profile pi_zero"
TOOL="$PY -m jetson_stabilizer.benchmarking.jetson.profile_timing"
if [ "$MEM_KB" -lt 1500000 ]; then
  # Pi Zero 2 W (512 MB): fewer decoded frames held in memory, no 720p.
  echo "== low-memory device: 480p and 360p, 120 frames"
  RUNS=("clips/480p.mp4 --frames 120" "clips/480p.mp4 --frames 120 --width 640 --height 360")
else
  RUNS=("clips/480p.mp4 --frames 300" "clips/720p.mp4 --frames 300")
fi

TEG=""
if [ $IS_JETSON = 1 ] && command -v tegrastats >/dev/null; then
  tegrastats --interval 500 > "$OUT/tegrastats.log" 2>&1 & TEG=$!
fi

for RUN in "${RUNS[@]}"; do
  echo "== $RUN  (all cores, profile thread setting)"
  $TOOL $RUN $PROFILES --repeats 3 | sed 's/}$/, "pinning": "none"}/' | tee -a "$OUT/timing.jsonl"
  echo "== $RUN  (one core, 1 thread)"
  taskset -c 0 $TOOL $RUN $PROFILES --repeats 3 --threads 1 | sed 's/}$/, "pinning": "core0"}/' | tee -a "$OUT/timing.jsonl"
done

[ -n "$TEG" ] && kill $TEG 2>/dev/null
command -v vcgencmd >/dev/null && { echo "after:"; vcgencmd measure_temp; vcgencmd get_throttled; } >> "$OUT/host.txt"

$PY summarize.py "$OUT/timing.jsonl" | tee "$OUT/summary.md"
echo "== done: $OUT"
