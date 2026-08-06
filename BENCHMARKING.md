# Reproducible benchmarking

Quality and hardware measurements answer different questions. The completed
output-based dataset evaluation supplies quality, crop, and distortion results.
The Jetson run supplies throughput, compute latency, memory, power, and thermal
results. Do not substitute desktop FPS for Jetson measurements.

## Jetson paper run

Use one representative prerecorded input for every profile and run:

```bash
bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4
```

Defaults are five measured repeats, 1,800 frames per repeat, three profiles,
500 synthetic correctness frames, 300 visual-output frames, 1-second telemetry,
and a 30-minute Nano-profile thermal soak. Override them without editing code:

```bash
REPEATS=5 MAX_FRAMES=1800 SOAK_MINUTES=30 SOAK_PROFILE=balanced \
  bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4
```

For a fast installation check:

```bash
REPEATS=1 MAX_FRAMES=300 SYNTHETIC_FRAMES=240 SOAK_MINUTES=0 \
  bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4
```

The timestamped result directory contains:

- exact Git, input, configuration, JetPack/L4T, power-mode, CPU, and software metadata;
- raw per-frame CSVs and unabridged command logs;
- `tegrastats` and `/usr/bin/time -v` output for every measured repeat;
- per-run JSON summaries and synthetic correctness results;
- stabilized videos, side-by-side videos, contact sheets, and visual-run metrics;
- `paper-runs.csv` with every repeat;
- `paper-summary.csv`, `.json`, and `.md` with mean, standard deviation, power,
  temperature, validity, acceptance, and maximum memory.

`tegrastats` power is reported only when the platform exposes `VDD_IN` or
`POM_5V_IN`. Missing readings remain blank rather than being invented.

## Quality evaluation

The public-dataset runner is separate because it renders method outputs and
applies independent registration-based paper metrics:

```bash
MANIFEST=/path/to/motionstab-test.csv \
  bash scripts/run_paper_evaluation.sh
```

Use `scripts/run_ablation_evaluation.sh` for the declared component ablations
and `scripts/run_crop_coverage_evaluation.sh` for independent border/crop
coverage. See [`paper/README.md`](paper/README.md) for artifact requirements.

## Reporting rules

- Keep input, resolution, codec, frame count, profile, OpenCV threads, and power
  mode identical across compared methods.
- Report all repeats, not only the fastest one.
- Separate algorithm-only file throughput from camera delivery and encode cost.
- Report missing telemetry as missing.
- Preserve raw CSVs, telemetry, hashes, failures, and the dirty-tree flag.
- Treat the estimator-derived trajectory diagnostic as a regression measure,
  not an independent quality metric.
