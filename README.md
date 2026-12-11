# JetsonStab

[![Verify](https://github.com/cadengraf/VideoStabilization/actions/workflows/verify.yml/badge.svg)](https://github.com/cadengraf/VideoStabilization/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

JetsonStab uses causal global similarity stabilization with crop constraints and
risk-aware attenuation on NVIDIA Jetson. The method runs on CPU OpenCV. The
installable package exposes a frame API, webcam/file adapters, and a validated
deployment profile. Research benchmarks and paper artifacts stay in this
checkout and are not included in the library wheel.

## Run the app

Edit [config.yaml](config.yaml), especially `capture.source`, then run:

```bash
make setup
make run
```

The short file lists the settings most people change. It inherits validated
method defaults from the `jetson` profile; add any advanced key to this YAML
under its section to override that default. Set `capture.source` to a video
path, camera index such as `0`, a `/dev/video*` device, or a stream URL.
Relative paths resolve from the config file's directory. The supplied settings
record to `results/outputs/stabilized.mp4`, write `results/outputs/metrics.csv`, and show a
preview. Use `make run CONFIG=path/to/config.yaml` for another YAML file.

`make help` lists the routine commands.

## Use it as a library

Install the checkout or a built wheel in the target project. On Jetson, keep
JetPack's OpenCV available through a virtual environment made with
`--system-site-packages`. On a desktop without OpenCV, use the desktop extra:

```bash
python -m pip install -e .              # Jetson with system OpenCV
python -m pip install -e ".[desktop]"  # desktop without OpenCV
```

For frames supplied by another application, keep one stateful object per stream:

```python
from jetson_stabilizer import Stabilizer

stabilizer = Stabilizer()
stable_frame = stabilizer(frame, timestamp=camera_timestamp_seconds)
# Or: result = stabilizer.process_result(frame, timestamp=...)
```

For files or a camera managed by the library:

```python
from jetson_stabilizer import open_webcam, stabilize_video

summary = stabilize_video("input.mp4", "stable.mp4")
with open_webcam(0) as camera:
    ok, stable_frame = camera.read()  # OpenCV-style (ok, frame)
```

The installed command also works outside this checkout:

```bash
jetsonstab --config config.yaml
```

`Stabilizer()` loads a fresh
validated deployment profile. Pass a config path, a `StabilizerConfig`, or
dotted `overrides={"crop.min_zoom": 1.05}` for another operating point. Set
`foreground_guard=False` only when reproducing the paper's frozen engine; the
live API enables that guard by default.

## Choose a deployment profile

Select an installed profile with `Stabilizer(profile="...")` or a top-level
`profile:` line in your YAML. Each profile file records the test that selected it.

| Profile | Delay | Field of view | Use |
|---|---|---|---|
| `jetson` (default) | 0 frames | 1.08 crop, no borders | Shipped default; foreground guard on |
| `zero_delay_wide` | 0 frames | full frame, black borders | Most field of view; guard off |
| `pi_zero` | 0 frames | full frame, black borders | Low compute (160x90 motion); Raspberry Pi Zero 2 W |
| `lookahead_100ms` | 3 frames (~99 ms) | 1.08 crop | Smoother output when delay is acceptable |

Measure per-frame compute on the target device (decode excluded):

```bash
python -m jetson_stabilizer.benchmarking.jetson.profile_timing input.mp4 \
  --profile jetson --profile zero_delay_wide --profile pi_zero \
  --width 854 --height 480 --repeats 3 > timing.jsonl
```

The optional `motion.backend: dis` (dense optical flow) works with every profile
but is off by default: it did not improve shake on fresh clips
(`configs/test_relaxed_gates_fresh.yaml`).

## Find the method

Start at [the method pipeline](jetson_stabilizer/causal_global_stabilization/pipeline.py) to see how the
stages fit together. [the frame engine](jetson_stabilizer/causal_global_stabilization/frame_engine.py)
runs them for each frame. The [method map](jetson_stabilizer/causal_global_stabilization/README.md)
links each stage to its implementation; the [method guide](docs/guides/METHOD.md)
explains the algorithm and its limits.

| Path | Role |
|---|---|
| `jetson_stabilizer/causal_global_stabilization/` | Stabilization pipeline, motion, trajectory, crop, risk, and rendering |
| `jetson_stabilizer/api.py` | Public library interface for frames, files, and cameras |
| `jetson_stabilizer/config.py`, `capture.py`, `cli.py` | Settings and application adapters |
| `jetson_stabilizer/benchmarking/` | Checkout-only research tools, grouped into `jetson/`, `paper/`, and `figures/` |
| `configs/` | Research and hardware settings |
| `results/videos/` | Input videos for the app |
| `results/outputs/` | Generated videos, metrics, and visual comparisons |
| `docs/` | Guides, measured results, and manuscript |

`results/` also retains saved experiment runs at their original paths so their
provenance records continue to refer to the same artifacts. Its data files are
ignored by Git. The installable wheel contains the runtime package and profile,
not benchmarking tools or local results.

## Benchmarks and paper

The [current research cycle](docs/research/NEXT_STEPS.md) links the frozen
working baseline, [experiment index](docs/research/EXPERIMENT_INDEX.md),
five-paper review, completed development pilot and continuous camera harness.
For decisions without playback preference, use the
[automatic known-motion validation](docs/guides/OBJECTIVE_VALIDATION.md).
`make objective-evaluate OBJECTIVE_OUTPUT=results/new-run` records the full
pixel-based suite; `make objective-check` also returns nonzero when a declared
criterion fails or a measurement is inconclusive.

A new matched Jetson run uses [configs/benchmark.yaml](configs/benchmark.yaml)
for the bundle path, input clips, clock proof, and repetitions. Edit that file
for the machine, then run one stage at a time:

```bash
make benchmark-prepare
make benchmark
make benchmark-analyze
```

See the [visual comparisons](docs/research/RESULTS.md#visual-comparisons) for matched Jetson charts and synchronized videos. Completed source-frozen runs already exist outside the checkout; see the
[benchmark guide](docs/guides/BENCHMARKING.md) before starting another run.
`make paper` validates and builds the existing manuscript assets. It does not
rerun experiments. The [paper README](docs/paper/README.md)
records the remaining human review and author information.

Historical study and hardware commands remain available for reproducibility.
They are not part of the default deployment workflow. Results and datasets in
this checkout are ignored local artifacts; frozen source bundles retain their
own hashes. See the [documentation map](docs/README.md),
[deployment selection](docs/research/DEPLOYMENT_SELECTION.md), and
[MIT license](LICENSE).
