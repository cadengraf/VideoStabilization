# InstantStab

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Zero-delay video stabilization for embedded cameras.** Each frame is stabilized the moment it arrives: no
lookahead, no buffering, no GPU.

| Best real-time result (NUS benchmark, 143 clips) | |
|---|---|
| Shake removed (median) | **29.1%**, best of every real-time method tested |
| Delay | **0 frames** |
| Image kept | **96%** (no crop; black borders allowed) |
| Speed, one CPU core | **~220 fps** at 360p, **~140 fps** at 720p |

## Side by side

Original on the left, InstantStab on the right. These clips were **not hand-picked**: each one is the clip with
the median result in its category (rule fixed before the benchmark ran), so they show typical results.

**Regular** (category median: 53.5% shake removed)

<img src="docs/assets/regular.gif" alt="Original vs InstantStab, Regular" width="100%">

| **Running** (category median 40.1%) | **Zooming** (category median 33.0%) |
|---|---|
| <img src="docs/assets/running.gif" alt="Original vs InstantStab, Running"> | <img src="docs/assets/zooming.gif" alt="Original vs InstantStab, Zooming"> |

**Where it does not help yet: fast rotation** (QuickRotation, category median −1.5%):

<img src="docs/assets/quickrotation.gif" alt="Original vs InstantStab, QuickRotation" width="70%">

## Quick start

```bash
git clone https://github.com/cadengraf/VideoStabilization.git
cd VideoStabilization
make setup                                        # creates .venv and installs everything (once)
.venv/bin/jetsonstab examples/running.mp4 --profile instantstab
```

That writes two videos to `outputs/`:

- `running_instantstab.mp4`: the stabilized video
- `running_instantstab_compare.mp4`: original and stabilized side by side

Run it on your own video the same way, or use your webcam:

```bash
.venv/bin/jetsonstab path/to/your_video.mp4 --profile instantstab
.venv/bin/jetsonstab 0 --profile instantstab          # live webcam preview (q to quit)
make demo VIDEO=path/to/your_video.mp4 PROFILE=instantstab
```

Without cloning: `pip install "jetsonstab[desktop] @ git+https://github.com/cadengraf/VideoStabilization.git"`,
then `jetsonstab your_video.mp4 --profile instantstab`.

## Benchmark

All 143 clips of the [NUS video stabilization dataset](http://liushuaicheng.org/SIGGRAPH2013/database.html),
six categories. Every method's output is scored by the same independent evaluator, which re-estimates camera
motion from the pixels and never sees the stabilizer's own numbers.

| Method | Delay | Shake removed (median) | Shake removed (mean) | Image kept | Black border | Distortion (p05) | ms/frame 360p | ms/frame 720p |
|---|---|---|---|---|---|---|---|---|
| input | - | 0.0% | 0.0% | 100% | 0.0% | 1.000 | - | - |
| `jetson` | 0 | 2.4% | 5.5% | 89% | 0.0% | 0.982 | 6.1 | 8.4 |
| **`instantstab`** | 0 | 29.1% | 28.1% | 96% | 4.5% | 0.983 | 4.5 | 7.0 |
| `pi_zero` | 0 | 28.5% | 27.8% | 96% | 4.4% | 0.984 | 2.7 | 5.2 |
| `lookahead_100ms` | 3 frames (100 ms) | 8.1% | 12.5% | 90% | 0.0% | 0.983 | 6.3 | 9.1 |
| `quality` | 0 | 2.2% | 3.8% | 83% | 0.0% | 0.980 | 12.5 | 15.5 |
| libvidstab | whole video (offline) | 61.3% | 61.0% | 96% | 4.4% | 0.979 | - | - |

- **Shake removed**: how much of the high-frequency camera shake is gone (higher is better). 0% = unchanged.
- **Image kept**: share of the original picture still visible. Cropping profiles zoom in and lose the edges.
- **Black border**: share of the output that is black fill (InstantStab keeps the full frame and accepts borders).
- **Distortion**: 1.0 = no warping beyond shift, rotation and scale.
- **ms/frame**: one CPU thread of an Intel i9-13900K, decode excluded. On-device Jetson / Pi timing:
  `make transfer` and `make device-run` ([tools/device_timing/](tools/device_timing/README.md)).
- **libvidstab** (FFmpeg two-pass) is an *offline* reference: it reads the whole video before smoothing, so it
  cannot run live. It shows how much shake a non-real-time method removes on the same clips.

<details>
<summary>Shake removed per category (median)</summary>

| Method | Regular | Crowd | Parallax | QuickRotation | Running | Zooming |
|---|---|---|---|---|---|---|
| `jetson` | 25.9% | 2.0% | 3.1% | -6.1% | 1.8% | 5.5% |
| `instantstab` | 53.5% | 25.3% | 30.9% | -1.5% | 40.1% | 33.0% |
| `pi_zero` | 53.0% | 24.0% | 30.6% | -1.4% | 40.5% | 32.4% |
| `lookahead_100ms` | 41.5% | 7.4% | 11.9% | -4.2% | 7.8% | 10.7% |
| `quality` | 26.7% | 1.9% | 3.2% | -16.3% | 2.2% | 7.6% |
| libvidstab | 78.8% | 58.2% | 62.7% | 35.0% | 78.9% | 58.7% |

Clips per category: Regular 23, Crowd 23, Parallax 17, QuickRotation 29, Running 22, Zooming 29

</details>

NUS clips were also used during development, so this is an in-distribution benchmark, not a held-out test.
Protocol: [configs/experiments/benchmark_readme_nus.yaml](configs/experiments/benchmark_readme_nus.yaml).
Rebuild the tables and GIFs with `make readme-media`.

## Profiles

InstantStab is the `instantstab` profile. The others trade field of view, delay or compute:

| Profile | Delay | Frame | Use |
|---|---|---|---|
| **`instantstab`** | 0 | full frame, black borders | Best zero-delay stabilization |
| `pi_zero` | 0 | full frame, black borders | InstantStab with 160x90 motion estimation for a Raspberry Pi Zero 2 W |
| `jetson` | 0 | 8% crop, no borders | Package default; never shows black borders |
| `lookahead_100ms` | 3 frames | 8% crop | Smoother when 100 ms of delay is acceptable |
| `quality` | 0 | crop | Profile used in the paper |

`--profile all` runs every profile and writes one grid video to compare them. `jetsonstab --list-profiles`
lists them. Each profile file in [jetson_stabilizer/profiles/](jetson_stabilizer/profiles/) records the
experiment that selected it.

## Use it from Python

```python
from jetson_stabilizer import Stabilizer, stabilize_video

stabilizer = Stabilizer(profile="instantstab")      # one object per camera stream
stable = stabilizer(frame, timestamp=t)             # frame in, stabilized frame out, same call

stabilize_video("input.mp4", "stable.mp4", profile="instantstab")
```

`stabilizer.process_result(frame)` also returns the motion, crop and timing telemetry. On Jetson, create the
virtual environment with `--system-site-packages` so JetPack's OpenCV (with GStreamer) is used.

## How it works

Feature tracks between consecutive frames give a global similarity motion (shift, rotation, scale). A causal
filter smooths the accumulated camera path using only past frames, and each frame is warped from its measured
pose to the smoothed one. Motion-quality checks reject bad estimates so a single failure cannot throw the image.
See the [method guide](docs/guides/METHOD.md) and start reading code at
[pipeline.py](jetson_stabilizer/causal_global_stabilization/pipeline.py).

## Repository layout

| Path | Contents |
|---|---|
| [jetson_stabilizer/](jetson_stabilizer/) | The installable package: [api.py](jetson_stabilizer/api.py), [quick.py](jetson_stabilizer/quick.py) (the `jetsonstab VIDEO` command), [profiles/](jetson_stabilizer/profiles/) |
| [jetson_stabilizer/causal_global_stabilization/](jetson_stabilizer/causal_global_stabilization/README.md) | The method: motion estimation, causal smoothing, crop, rendering |
| [examples/](examples/README.md) | Two short test clips (NUS, Apache-2.0) |
| [main.py](main.py), [config.yaml](config.yaml) | Config-file app for cameras and streams: `make run` |
| [configs/](configs/README.md) | Device settings and the declared experiment protocols |
| [tools/](tools/) | On-device timing, README media builder |
| [tests/](tests/) | `make test` |
| [docs/](docs/README.md) | Method guide, research record, paper |

`make help` lists every command.

## Research

Every experiment is declared in `configs/experiments/` before it runs and logged in the
[experiment index](docs/research/EXPERIMENT_INDEX.md); [docs/README.md](docs/README.md#current-state)
summarizes what was confirmed and what was rejected.

Example clips and benchmark data: NUS video stabilization dataset, Liu et al., *Bundled Camera Paths for Video
Stabilization*, SIGGRAPH 2013 (Apache-2.0 mirror on ModelScope).

[MIT license](LICENSE).
