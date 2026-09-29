# Frozen legacy-controller comparison

This workflow is independent of `make jetson` and does not promote or run a
coherence candidate. It measures the selected risk-aware controller with
legacy smoothing, a matched risk-disabled ablation, and an external two-pass
FFmpeg/libvidstab reference. Foreground guarding and learned tracking are off
to match the paper engine. Raw input is included in output quality evaluation.

## Prepare on the desktop

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.jetson.frozen_jetson prepare \
  --bundle results/jetson_legacy_bundle
tar -czf results/jetson-legacy-bundle.tar.gz -C results jetson_legacy_bundle
```

Preparation refuses to overwrite a bundle. It copies and hashes the full Python
package, benchmark scripts, configurations, dependency specifications, and two
explicit experiment profiles. Uncommitted source changes are captured as bytes;
the commit is context, not the sole source identifier. Source checks run before
and after measurement. Keep `freeze.json` with the bundle.

## Transfer and run on Jetson

Copy `jetson-legacy-bundle.tar.gz` to the Jetson repository directory. The Jetson
does not need to pull or modify its existing checkout. Use a path without spaces.
Its existing virtual environment must provide NumPy, PyYAML and JetPack OpenCV.
FFmpeg must include `vidstabdetect` and `vidstabtransform`; `tegrastats` is required.

From `~/Documents/Github/VideoStabilization` on the Jetson:

```bash
tar -xzf jetson-legacy-bundle.tar.gz
sudo jetson_clocks
sudo jetson_clocks --show > jetson-clocks-show.txt

cd jetson_legacy_bundle/source
../../.venv/bin/python -m jetson_stabilizer.benchmarking.jetson.frozen_jetson run \
  --bundle .. \
  --regular ../../datasets/MotionStab/MotionStab/Regular/0-unstab.mp4 \
  --quick-rotation ../../datasets/MotionStab/MotionStab/QuickRotation/0-unstab.mp4 \
  --clocks ../../jetson-clocks-show.txt
```

Adjust only the two video paths if your MotionStab copy is elsewhere. Use
development clips only. The runner checks Jetson hardware, clock proof, FFmpeg
filters, and telemetry before measuring. It does not change the power mode;
use the same power mode/cooling as the previous experiment and report it.

Default: five repetitions, full clips, algorithm-only and encoded internal
trials, five two-pass external trials per clip, and a 30-minute selected-controller
Regular soak. Internal profile order alternates across repetitions. Outputs,
frame CSVs (including soak repetitions), telemetry, peak RSS, environment
versions, workload hashes, source hashes and result hashes are retained.
An existing `measurements` directory is never overwritten. Keep a failed bundle
for diagnosis and prepare a new bundle for a replacement run.

## Evaluate on the desktop

Copy the entire completed bundle back, including `measurements`. Then:

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.jetson.frozen_jetson analyze \
  --bundle /path/to/completed/jetson_legacy_bundle
```

Analysis verifies hashes, relocates paths, and evaluates the first encoded
repetition of each method using the frozen independent evaluator. All timing
repetitions remain in the systems summaries. Analysis writes `analysis/` and
refuses to overwrite it. It never opens a held-out dataset.

## Interpretation

- Two development clips establish a controlled systems comparison, not a
  population-level quality result or a new held-out pass.
- Internal profiles differ only in risk enablement. Their same-clip comparison
  isolates controller overhead; current defaults and historical results remain
  separately identified.
- Libvidstab is noncausal and has two passes. Its wall FPS includes both passes,
  process startup and encoding; it has no causal frame-deadline claim. It uses
  FFmpeg MPEG4 q=3 versus internal OpenCV MP4V. Codec settings and measurement
  boundaries differ, and external trials follow internal trials rather than
  randomized interleaving. This is an offline system reference, not proof of
  algorithm-only superiority or a matched external causal benchmark.
- The existing file-processing timer excludes acquisition. Soak processes
  restart between clips. Report frame-budget exceedances and repeated-file
  sustained throughput, not native-camera latency or uninterrupted-stream
  deadline reliability. The next external causal comparison remains separate.

Do not use `make evaluate` or the old candidate-based `make jetson` for this run.
