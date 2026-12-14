#!/usr/bin/env bash
# Runs ON THE DESKTOP. Packs the stabilizer + test clips, copies them to the
# device, runs the timing there, and copies the results back.
#
#   device_timing.sh transfer jetson@192.168.1.50   # pack, copy, unpack  (make transfer)
#   device_timing.sh run jetson@192.168.1.50        # run there, fetch   (make device-run)
#   device_timing.sh all jetson@192.168.1.50        # both
#   device_timing.sh pack                           # just build the tarball (USB route)
#
# Results land in results/device_timing/<host>_<time>/ (summary.md is the table).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CLIPS="${CLIPS:-$HOME/VIDSTAB/jetson_legacy_bundle_v2/measurements/QuickRotation/workloads}"   # folder with 480p.mp4 and 720p.mp4; override with CLIPS=...
BUILD="$ROOT/results/device_timing/build"
TAR="$ROOT/results/device_timing/device_timing.tar.gz"

pack() {
  rm -rf "$BUILD"; mkdir -p "$BUILD/device_timing/clips"
  rsync -a --exclude __pycache__ "$ROOT/jetson_stabilizer" "$BUILD/device_timing/"
  cp "$ROOT/tools/device_timing/run.sh" "$ROOT/tools/device_timing/summarize.py" "$BUILD/device_timing/"
  cp "$CLIPS/480p.mp4" "$CLIPS/720p.mp4" "$BUILD/device_timing/clips/"
  chmod +x "$BUILD/device_timing/run.sh"
  tar -czf "$TAR" -C "$BUILD" device_timing
  echo "packed: $TAR ($(du -h "$TAR" | cut -f1))"
}

usage() { sed -n 2,13p "$0"; exit 1; }
CMD="${1:-}"; TARGET="${2:-}"
case "$CMD" in pack) ;; transfer|run|all) [ -n "$TARGET" ] || usage ;; *) usage ;; esac

transfer() {
  pack
  echo "== copying to $TARGET"
  scp "$TAR" "$TARGET:~/"
  ssh "$TARGET" 'rm -rf ~/device_timing/jetson_stabilizer ~/device_timing/clips && tar -xzf ~/device_timing.tar.gz -C ~ && echo "unpacked to ~/device_timing"'
}

run() {
  echo "== running on $TARGET (a few minutes)"
  ssh -t "$TARGET" 'cd ~/device_timing && ./run.sh'
  echo "== fetching results"
  mkdir -p "$ROOT/results/device_timing"
  scp -r "$TARGET:~/device_timing/out/*" "$ROOT/results/device_timing/"
  LATEST=$(ls -td "$ROOT"/results/device_timing/*_20*/ | head -1)
  echo "== results: $LATEST"
  cat "$LATEST/summary.md"
}

case "$CMD" in
  pack) pack ;;
  transfer) transfer ;;
  run) run ;;
  all) transfer; run ;;
esac
