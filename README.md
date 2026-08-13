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

To render representative side-by-side videos from every MotionStab category:

```bash
make views
```

Open `outputs/views/CATEGORY/comparison.mp4`. These category views make failure
cases such as QuickRotation visible instead of hiding them in aggregate scores.

## Run the real-dataset benchmark

```bash
make setup
make benchmark
```

`make benchmark` automatically downloads and validates the official MotionStab dataset released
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
| `make dataset` | Download or validate official MotionStab |
| `python3 main.py` | Stabilize `videos/input.mp4` |
| `make views` | Render five prerecorded category comparison videos |
| `make benchmark` | Download data and run the full paper benchmark |
| `make benchmark-quick` | Short real-dataset systems check |
| `make benchmark-system` | Prerecorded 480p/720p/1080p Jetson systems study |
| `make test` | Unit and deterministic synthetic regression tests |
| `python3 webcam.py` | Explicitly open the default camera |

The offline commands never open a camera. Each launcher automatically uses the
project virtual environment created by `make setup`.

## Method

JetsonStab uses spatially distributed Shi–Tomasi features, pyramidal optical
flow, forward/backward consistency, RANSAC, spatial-coverage and residual gates,
a phase-correlation fallback, composed similarity transforms, timestamp-aware
causal trajectory filtering, sustained-rotation intent handling, and
crop-feasible correction. The crop constraint
reduces correction when the declared zoom cannot cover the requested warp,
rather than hiding invalid output with reflected borders.

Deployment profiles use a constant `1.08` crop. This costs about 8% in linear
field of view, but avoids adaptive-zoom breathing and gives the stabilizer enough
border budget to remove substantially more ordinary hand-held jitter. Fast,
deliberate rotations remain a documented failure case rather than being hidden
by a larger crop.

The complete 220-video result, paired confidence intervals, and category failure
analysis are recorded in
[`docs/paper/LOW_JITTER_RESULTS_20260807.md`](docs/paper/LOW_JITTER_RESULTS_20260807.md).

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
system_benchmark.py   zero-argument multi-resolution systems benchmark
views.py              zero-argument category comparison renderer
webcam.py             explicit camera launcher
```

See [Jetson setup](docs/JETSON.md), [benchmark protocol](docs/BENCHMARKING.md),
and [contribution guidance](CONTRIBUTING.md). JetsonStab is research-alpha
software released under the [MIT License](LICENSE).
