# JetsonStab

[![Tests](https://github.com/cadengraf/VideoStabilization/actions/workflows/tests.yml/badge.svg)](https://github.com/cadengraf/VideoStabilization/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

JetsonStab is a causal, CPU/OpenCV video stabilizer for NVIDIA Jetson. It uses
one globally coherent similarity warp: no neural checkpoint, mesh deformation,
or adaptive zoom breathing is required by the default method.

## Stabilize a prerecorded video

```bash
make setup
cp /path/to/video.mp4 videos/input.mp4
python3 main.py
```

Open `outputs/demo/comparison.mp4`. The same run also writes
`stabilized.mp4`, a contact sheet, frame metrics, and `summary.json`. Nothing in
this workflow opens a camera.

## Research workflow

The paper pipeline enforces dataset order and prints progress directly in the
terminal:

```bash
make benchmark          # synthetic + MotionStab development gate
make evaluate           # checks the gate; asks for DeepStab only after a pass
make dataset-deepstab   # then install the official held-out corpus once
make evaluate           # frozen DeepStab + external-baseline evaluation
make jetson             # locked unless held-out quality passed
```

`make evaluate` first verifies the frozen candidate and protocol hashes. It
cannot inspect or download DeepStab after a failed development run. After a
pass, it evaluates DeepStab once and runs the external two-pass libvidstab
implementation through the identical output evaluator. NUS is recorded as
spent test data and is never used for tuning.

The full-warp risk controller passed the measured MotionStab/synthetic quality
criteria. A final reproducibility rerun is currently required because the
freeze boundary was expanded to include dataset selection and the external
baseline adapter; see [results](docs/RESULTS.md).

## Other commands

| Command | Purpose |
|---|---|
| `make dataset` | Download or validate MotionStab |
| `make views` | Render one comparison video per MotionStab category |
| `make test` | Unit and deterministic synthetic tests |
| `make check` | Full local CI check |
| `make webcam` | Explicitly open the default camera |

The offline commands never open a camera. `make setup` uses JetPack's system
OpenCV when available.

## Method and limitations

The estimator uses grid-distributed Shi–Tomasi features, pyramidal LK,
forward/backward consistency, RANSAC quality gates, and a phase-correlation
fallback. It composes similarity transforms, filters the camera path causally,
detects deliberate turns, constrains correction to the crop budget, and logs
confidence, crop pressure, timing, and risk-controller activation.

The default deployment profile uses a constant 1.08 crop. It is strong on
ordinary handheld motion. The experimental controller attenuates the complete
global Sim(2) warp toward identity when a fast turn makes correction risky;
this also removes rather than adds crop zoom. It remains isolated from the
default deployment profile until held-out DeepStab evaluation passes.

## Repository layout

```text
configs/             deployment and research-candidate profiles
jetson_stabilizer/   method and reproducible evaluator
tests/               unit and regression tests
docs/                protocol, results, Jetson notes, and manuscript
main.py              zero-argument prerecorded-video demo
benchmark.py         zero-argument development benchmark
dataset.py           zero-argument MotionStab setup
webcam.py            explicit live-camera launcher
```

See the [benchmark protocol](docs/BENCHMARKING.md), [measured results](docs/RESULTS.md),
and [Jetson setup](docs/JETSON.md). Released under the [MIT License](LICENSE).
