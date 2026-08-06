# Desktop benchmarking

Benchmark three different things separately. A webcam run combines all three
and is not a repeatable algorithm benchmark.

## Run everything unattended

The repository includes a resumable suite that runs diagnostics, unit tests,
clean and moving-foreground synthetic tests, three repeated file-throughput
runs, encode-inclusive runs, and the complete MotionStab manifest for the Nano,
balanced, and Orin-quality profiles:

```bash
bash scripts/run_desktop_benchmarks.sh
```

To leave it running after closing the terminal:

```bash
nohup bash scripts/run_desktop_benchmarks.sh \
  > desktop-benchmark.log 2>&1 &

tail -f desktop-benchmark.log
```

The first log line gives the timestamped result directory. To resume an
interrupted run, reuse it:

```bash
RESULT_DIR=results/desktop_benchmark_YYYYMMDD_HHMMSS \
  bash scripts/run_desktop_benchmarks.sh
```

Completed steps have `.done` markers and are skipped. Raw logs, system metadata,
per-frame CSVs, encoded examples, per-video dataset results, bootstrap
summaries, manifest/config hashes, and a final `status.txt` remain in that
directory. Override workload size with `SYNTHETIC_FRAMES`, `RUNTIME_REPEATS`,
`RUNTIME_MAX_FRAMES`, or `DATASET_MAX_FRAMES`; set `RUN_ENCODE=0` to omit the
encode-inclusive pass.

## 1. Correctness with known motion

Run the deterministic synthetic test in the same environment used for the
application:

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m tools.benchmark_synthetic \
  --config configs/jetson_balanced.yaml \
  --frames 1000 --moving-foreground --check \
  --output-json results/synthetic-balanced.json
```

This reports transform error, estimator coverage, high-frequency reduction,
deliberate-pan gain, endpoint lag, valid-pixel ratio, and algorithm throughput.
The `--check` thresholds make it suitable for regression testing.

Synthetic performance is not a public-dataset result. Its purpose is to catch
sign, coordinate, smoothing, crop, and correspondence regressions with exact
ground truth.

## 2. Controlled algorithm throughput

Use the same prerecorded input for every method. Disable preview and output
encoding when measuring the stabilizer itself:

```bash
python -m jetson_stabilizer \
  --config configs/jetson_balanced.yaml \
  --source benchmark-input.mp4 --backend file \
  --no-preview --max-frames 1800 \
  --metrics results/desktop-algorithm.csv

python -m tools.summarize_metrics results/desktop-algorithm.csv \
  --width 640 --height 480 \
  --output-json results/desktop-algorithm.json
```

File input uses the video's nominal frame interval for smoothing, while the
application processes frames as quickly as possible. The final console FPS is
decode plus stabilization throughput. The JSON separates read/decode, motion,
warp, preview, and processing latency.

Run at least one warm-up followed by three measured repetitions:

```bash
python -m jetson_stabilizer \
  --config configs/jetson_balanced.yaml \
  --source benchmark-input.mp4 --backend file \
  --no-preview --max-frames 300

for run in 1 2 3; do
  python -m jetson_stabilizer \
    --config configs/jetson_balanced.yaml \
    --source benchmark-input.mp4 --backend file \
    --no-preview --max-frames 1800 \
    --metrics "results/desktop-run-${run}.csv"
done
```

Do not compare one configuration with preview enabled against another with it
disabled. Also keep resolution, codec, OpenCV thread count, power mode, and
background workload fixed.

To measure the complete software path, repeat with output encoding:

```bash
python -m jetson_stabilizer \
  --config configs/jetson_balanced.yaml \
  --source benchmark-input.mp4 --backend file --no-preview \
  --output results/encoded-output.mp4 \
  --metrics results/desktop-with-encode.csv
```

Report algorithm-only and decode/stabilize/encode throughput separately.

## 3. Video-disjoint dataset evaluation

Build a manifest for MotionStab-style `*-unstab.mp4`/`*-stab.mp4` pairs:

```bash
python -m tools.build_manifest \
  /home/megrad/Downloads/MotionStab/MotionStab \
  --pattern '*-unstab.mp4' \
  --split test \
  --output manifests/motionstab-test.csv
```

Evaluate every video:

```bash
python -m tools.evaluate_manifest manifests/motionstab-test.csv \
  --config configs/jetson_balanced.yaml \
  --split test \
  --output-dir results/motionstab-balanced
```

The output contains:

- `per_video.csv`, where each video is one statistical unit;
- `summary.json`, with completion rate, mean, median, and video-level bootstrap
  confidence intervals;
- manifest and config SHA-256 hashes plus Python/OpenCV/platform metadata.

Run each configuration against the identical manifest:

```bash
python -m tools.evaluate_manifest manifests/motionstab-test.csv \
  --config configs/jetson_nano.yaml \
  --output-dir results/motionstab-nano

python -m tools.evaluate_manifest manifests/motionstab-test.csv \
  --config configs/jetson_orin_quality.yaml \
  --output-dir results/motionstab-orin-quality
```

The included trajectory reduction is derived from JetsonStab's own motion
estimator. It is useful for regressions and ablations but is not an independent
paper-quality metric. For a paper, add a pinned standard evaluator for
stability, distortion, and cropping, and use the paired reference videos only
according to that evaluator's protocol.

## 4. Live capture-to-output behavior

Use webcam runs only for latency, capture negotiation, drops, and subjective
inspection:

```bash
python -m jetson_stabilizer \
  --config configs/jetson_balanced.yaml \
  --source /dev/video0 --backend v4l2 \
  --width 640 --height 480 --fps 30 --fourcc MJPG \
  --no-adaptive-crop --zoom 1.04 \
  --metrics results/desktop-live.csv
```

Interpret the status fields as follows:

- `source`: measured camera delivery rate;
- `compute`: motion, warp, and preview time;
- `dropped`: frames overwritten by the latest-frame queue;
- `latency`: capture timestamp to completed output;
- `camera-limited`: source delivery is below the requested FPS;
- `processing`: processing or preview is setting the observed rate.

The running FPS is a cumulative average, while `source` is measured over a
recent window. Startup therefore can temporarily make source FPS appear higher
or lower than the final output rate.

## Desktop report checklist

Record:

- CPU, GPU, RAM, OS, Python, OpenCV, and input codec;
- config file and Git commit/dirty state;
- input resolution, frame rate, and number of frames;
- preview and encoder state;
- mean and p95 decode, motion, warp, and total processing time;
- throughput FPS and estimator rejection/fallback rate;
- mean/max zoom, zoom velocity, and minimum valid-pixel ratio;
- at least three repeated runs with mean and variation.

Use `python -m jetson_stabilizer --diagnose` to capture the OpenCV capabilities.
For CPU memory and utilization, `/usr/bin/time -v` can wrap the controlled file
run. If an NVIDIA desktop GPU is involved, capture `nvidia-smi` telemetry even
though the current OpenCV reference path is normally CPU-based.
