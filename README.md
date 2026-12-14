# JetsonStab

[![Verify](https://github.com/cadengraf/VideoStabilization/actions/workflows/verify.yml/badge.svg)](https://github.com/cadengraf/VideoStabilization/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Zero-delay video stabilization for embedded cameras (NVIDIA Jetson, Raspberry Pi). Each frame is stabilized as it
arrives using causal global similarity motion with crop and risk control, on CPU OpenCV. The installable package
provides a frame API, webcam/file adapters and validated deployment profiles. Research tools and the paper stay
in this checkout and are not part of the library wheel.

## Quick start

```bash
make setup          # create .venv and install the package (once)
make run            # stabilize the source set in config.yaml, with a live preview
make test           # run the unit tests
make help           # every command, grouped
```

[config.yaml](config.yaml) holds the settings most people change. Set `capture.source` to a video file (default
`results/videos/input.mp4`), a camera index such as `0`, a `/dev/video*` device or a stream URL. Output goes to
`results/outputs/stabilized.mp4` and `results/outputs/metrics.csv`. Any other setting can be added under its section
to override the profile default. Use `make run CONFIG=path/to/other.yaml` for another file.

## Choose a deployment profile

Set `profile:` in your YAML, or use `Stabilizer(profile="...")`. Each profile file in
[jetson_stabilizer/profiles/](jetson_stabilizer/profiles/) records the test that selected it.

| Profile | Delay | Field of view | Use |
|---|---|---|---|
| `jetson` (default) | 0 frames | 1.08 crop, no borders | Shipped default; foreground guard on |
| `zero_delay_wide` | 0 frames | full frame, black borders | Most field of view; guard off |
| `pi_zero` | 0 frames | full frame, black borders | Low compute (160x90 motion), Raspberry Pi Zero 2 W |
| `lookahead_100ms` | 3 frames (~99 ms) | 1.08 crop | Smoother output when delay is acceptable |
| `quality` | 0 frames | crop | Paper evaluation profile |

The optional `motion.backend: dis` (dense optical flow) works with every profile, but it is off by default: it did
not reduce shake on fresh clips ([configs/experiments/test_relaxed_gates_fresh.yaml](configs/experiments/test_relaxed_gates_fresh.yaml)).

## Time it on a Jetson or Pi

```bash
make transfer DEVICE=jetson@<ip>     # copy the stabilizer + test clips to the device
make device-run DEVICE=jetson@<ip>   # time every profile there and copy the results back
```

Results land in `results/device_timing/<host>_<time>/summary.md`. See [tools/device_timing/](tools/device_timing/README.md).

## Use it as a library

```bash
python -m pip install -e .              # Jetson (uses JetPack's system OpenCV)
python -m pip install -e ".[desktop]"   # desktop without OpenCV
```

Without cloning:

```bash
python -m pip install "jetsonstab[desktop] @ git+https://github.com/cadengraf/VideoStabilization.git"
```

```python
from jetson_stabilizer import Stabilizer, open_webcam, stabilize_video

stabilizer = Stabilizer(profile="zero_delay_wide")       # one object per stream
stable_frame = stabilizer(frame, timestamp=camera_timestamp_seconds)
result = stabilizer.process_result(frame)                # frame + motion/crop/timing telemetry

summary = stabilize_video("input.mp4", "stable.mp4")
with open_webcam(0) as camera:
    ok, stable_frame = camera.read()                     # OpenCV-style (ok, frame)
```

The installed command `jetsonstab --config config.yaml` also works outside this checkout. Pass
`overrides={"crop.min_zoom": 1.05}` for another operating point. On Jetson, create the virtual environment with
`--system-site-packages` so JetPack's OpenCV stays available.

## Repository layout

| Path | Contents |
|---|---|
| [main.py](main.py), [config.yaml](config.yaml) | The app: `make run` stabilizes the configured source |
| [jetson_stabilizer/](jetson_stabilizer/) | Installable package: [api.py](jetson_stabilizer/api.py) (public interface), [config.py](jetson_stabilizer/config.py), [profiles/](jetson_stabilizer/profiles/) |
| [jetson_stabilizer/causal_global_stabilization/](jetson_stabilizer/causal_global_stabilization/README.md) | The method: motion estimation, causal path smoothing, crop, risk control, rendering |
| [jetson_stabilizer/benchmarking/](jetson_stabilizer/benchmarking/README.md) | Checkout-only research tools: `paper/`, `jetson/`, `figures/` |
| [configs/](configs/README.md) | `hardware/`: device and benchmark settings. `experiments/`: declared experiment protocols |
| [tools/device_timing/](tools/device_timing/README.md) | On-device timing (`make transfer`, `make device-run`) |
| [tests/](tests/) | Unit and regression tests (`make test`) |
| [docs/](docs/README.md) | Guides, research record and the paper |
| `results/`, `datasets/` | Local videos, outputs, experiment runs and benchmark data (ignored by Git) |

To see how the method fits together, start at
[pipeline.py](jetson_stabilizer/causal_global_stabilization/pipeline.py), then
[frame_engine.py](jetson_stabilizer/causal_global_stabilization/frame_engine.py), which runs the stages for each
frame. The [method guide](docs/guides/METHOD.md) explains the algorithm and its limits.

## Research and paper

- **Current findings**: [docs/README.md](docs/README.md#current-state) summarizes what has been confirmed and what was rejected.
- **Experiment record**: every experiment is declared in `configs/experiments/` before it runs, and is logged in
  [experiment_registry.json](docs/research/experiment_registry.json). The generated
  [experiment index](docs/research/EXPERIMENT_INDEX.md) lists all of them.
- **Benchmarks**: `make benchmark-prepare`, `make benchmark` and `make benchmark-analyze` run a matched Jetson
  comparison using [configs/hardware/benchmark.yaml](configs/hardware/benchmark.yaml). `make objective-check` runs
  the known-motion suite ([guide](docs/guides/OBJECTIVE_VALIDATION.md)). See the [benchmark guide](docs/guides/BENCHMARKING.md).
- **Paper**: `make paper` validates and builds the manuscript from existing assets ([docs/paper/](docs/paper/README.md)).

[MIT license](LICENSE).
