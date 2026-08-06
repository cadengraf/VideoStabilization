# JetsonStab

[![Tests](https://github.com/cadengraf/VideoStabilization/actions/workflows/tests.yml/badge.svg)](https://github.com/cadengraf/VideoStabilization/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

JetsonStab is one causal, confidence-aware OpenCV video stabilizer designed for
real-time NVIDIA Jetson deployment. The repository contains no alternative
stabilizer implementation or runtime neural checkpoint.

## Stabilize a video

```bash
make setup
cp /path/to/video.mp4 videos/input.mp4
python3 main.py
```

No flags and no webcam are used. Results appear in `outputs/demo/` as a
full-resolution stabilized video, side-by-side video, contact sheet, per-frame
CSV, and JSON summary.

## Run the real-dataset benchmark

```bash
make setup
python3 dataset.py
python3 benchmark.py
```

`dataset.py` downloads and validates the official MotionStab dataset released
with the ICCV 2023 NNDVS paper. It contains paired stable/unstable videos across
Regular, QuickRotation, Crowd, Parallax, and Zooming categories. The source is
the [official NNDVS repository](https://github.com/liuzhen03/NNDVS), not a video
invented by this project.

`benchmark.py` automatically:

1. validates every stable/unstable pair and builds a deterministic manifest;
2. selects `Regular/0-unstab.mp4` as the identical hardware workload;
3. measures Nano, balanced, and Orin-quality profiles with repeated runs;
4. records Jetson power, temperature, memory, latency, throughput, and metadata;
5. performs a 30-minute thermal soak;
6. evaluates JetsonStab over the complete paired dataset with independent
   output-based stability, FOV, distortion, correlation, and coverage metrics;
7. writes raw results and paper-ready CSV, JSON, Markdown, LaTeX, and plots.

Everything goes into one `results/benchmark_YYYYMMDD_HHMMSS/` directory. A short
installation check is available as `make benchmark-quick`; it uses the real
dataset but skips the full quality evaluation and thermal soak.

Published numbers from another paper are directly comparable only when the
same dataset split, official method outputs, and identical evaluator are used.
JetsonStab therefore reports its own MotionStab results against the unchanged
input and paired stable reference; it does not relabel differently computed
numbers from another paper as a head-to-head result.

## Commands

| Command | Result |
|---|---|
| `make setup` | Create/update the environment |
| `python3 dataset.py` | Download and validate official MotionStab |
| `python3 main.py` | Stabilize `videos/input.mp4` |
| `python3 benchmark.py` | Full dataset-quality and Jetson-systems benchmark |
| `make benchmark-quick` | Short real-dataset systems check |
| `make test` | Unit and deterministic synthetic regression tests |
| `python3 webcam.py` | Explicitly open the default camera |

The offline commands never open a camera. Each launcher automatically uses the
project virtual environment created by `make setup`.

## Method

JetsonStab uses spatially distributed Shi–Tomasi features, pyramidal optical
flow, forward/backward consistency, RANSAC, spatial-coverage and residual gates,
a phase-correlation fallback, composed similarity transforms, timestamp-aware
causal trajectory filtering, and crop-feasible correction. The crop constraint
reduces correction when the declared zoom cannot cover the requested warp,
rather than hiding invalid output with reflected borders.

The implementation is CPU/OpenCV and requires no PyTorch model. Strong
parallax, rolling shutter, extreme rotation, and dominant independently moving
foregrounds remain explicit limitations.

## Profiles

- `nano`: lowest compute cost and default deployment profile;
- `balanced`: stronger estimator for Orin Nano/NX;
- `orin_quality`: largest estimator and adaptive crop budget;
- `jetson_csi.yaml`: explicit CSI live-capture configuration.

The benchmark measures all three algorithm profiles. Advanced demo users can
select one without editing code:

```bash
JETSONSTAB_PROFILE=balanced python3 main.py
```

## Repository layout

```text
jetson_stabilizer/   stabilizer plus internal evaluation code
configs/             deployment and ablation profiles
datasets/            ignored public datasets and download instructions
docs/                benchmark protocol and manuscript artifacts
tests/               unit and regression tests
videos/              ignored user input videos
main.py               zero-argument video demo
dataset.py            zero-argument official dataset setup
benchmark.py          zero-argument paper benchmark
webcam.py             explicit camera launcher
```

See [Jetson setup](docs/JETSON.md), [benchmark protocol](docs/BENCHMARKING.md),
and [contribution guidance](CONTRIBUTING.md). JetsonStab is research-alpha
software released under the [MIT License](LICENSE).
