# InstantStab

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Zero-delay video stabilization for embedded cameras.** Each frame is stabilized the moment it arrives: no
lookahead, no buffering, no GPU.

On the 220-clip MotionStab benchmark, InstantStab removes more camera shake than
[NNDVS](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Minimum_Latency_Deep_Online_Video_Stabilization_ICCV_2023_paper.html)
(ICCV 2023, a deep-learning online stabilizer) on **166 of 220 clips**, running on one CPU core:

| MotionStab, 220 clips | Delay | Runs on | Shake removed (median) | Clips where InstantStab removes more |
|---|---|---|---|---|
| **InstantStab (ours)** | **0** | **1 CPU core, ~220 fps at 360p** | **68.2%** | - |
| NNDVS (ICCV 2023) | 0 | neural network | 55.3% | 166 of 220 |
| vidgear Kalman | 0 | CPU | 63.8% | 178 of 220 |
| FFmpeg deshake | 0 | CPU | 14.5% | 203 of 220 |

MotionStab's shake is synthetic (see below); on the real handheld footage of NUS, InstantStab ties the best other
zero-delay method. Full results on both datasets, including offline methods, are in [Benchmark](#benchmark).

## Side by side

Left: the original video. Right: InstantStab, stabilizing each frame the moment it arrives. The faint grid lines
stay fixed, so shake shows up as the picture moving against them.

**Walking, 70% of shake removed**

<img src="docs/assets/showcase_1.webp" alt="Original vs InstantStab, walking clip (NUS Regular/8)" width="100%">

**Walking, 62%**

<img src="docs/assets/showcase_2.webp" alt="Original vs InstantStab, walking clip (NUS Regular/12)" width="100%">

**Walking, 54%**

<img src="docs/assets/showcase_3.webp" alt="Original vs InstantStab, walking clip (NUS Regular/13)" width="100%">

**Walking, 44%**

<img src="docs/assets/showcase_4.webp" alt="Original vs InstantStab, walking clip (NUS Regular/19)" width="100%">

**Zooming, 38%**

<img src="docs/assets/showcase_5.webp" alt="Original vs InstantStab, zooming clip (NUS Zooming/1)" width="100%">

<sub>These are strong examples, not typical ones. Both panels are trimmed by the same 5% on each edge; the clips
shown are every NUS clip whose stabilized output stays free of black edges under that trim, so the walking footage
dominates. Typical results across all clips, including running and fast turns where InstantStab does much less,
are in the [Benchmark](#benchmark).</sub>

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

InstantStab against outside methods on two public datasets. Every output is scored by the same independent
evaluator, which re-estimates camera motion from the pixels and never sees a stabilizer's own numbers. Outside
methods run with their library defaults, untuned.

**MotionStab** (220 clips; [Zhang et al., ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Minimum_Latency_Deep_Online_Video_Stabilization_ICCV_2023_paper.html))

MotionStab's steady videos were filmed on a hand-held stabilizer rig; its shaky videos were made from them by adding
camera shake taken from other real videos. So the shake is real camera motion, but added synthetically, and the
*steady original* row is the ground truth each shaky clip was made from.

| Method | Delay | Shake removed (median) | Shake removed (mean) | Clips made worse | Image kept | Black border |
|---|---|---|---|---|---|---|
| **InstantStab (ours)** | 0 | **68.2%** | **52.8%** | 28 | 96% | 3.9% |
| NNDVS (ICCV 2023, neural network; official outputs) | 0 | 55.3% | 46.2% | 1 | 97% | 3.0% |
| vidgear Kalman | 0 | 63.8% | 16.0% | 49 | 93% | 7.3% |
| FFmpeg deshake | 0 | 14.5% | 10.4% | 65 | 98% | 2.4% |
| vidgear (default mode) | 25 frames | 67.9% | 25.3% | 34 | 96% | 3.8% |
| *libvidstab (offline, not real-time)* | whole video | 85.5% | 77.8% | 0 | 97% | 3.2% |
| *Steady original (dataset ground truth)* | - | 83.1% | 69.4% | 0 | 98% | 2.0% |

**NUS** (143 clips; [Liu et al., SIGGRAPH 2013](http://liushuaicheng.org/SIGGRAPH2013/database.html))

| Method | Delay | Shake removed (median) | Shake removed (mean) | Clips made worse | Image kept | Black border |
|---|---|---|---|---|---|---|
| **InstantStab (ours)** | 0 | 29.1% | 28.1% | 19 | **96%** | 4.5% |
| vidgear Kalman | 0 | 33.8% | 29.1% | 16 | 92% | 7.7% |
| FFmpeg deshake | 0 | -0.7% | 0.6% | 74 | 96% | 3.6% |
| vidgear (default mode) | 25 frames | 45.2% | 43.7% | 2 | 96% | 4.0% |
| *libvidstab (offline, not real-time)* | whole video | 61.3% | 61.0% | 0 | 96% | 4.4% |

**Speed**, one thread of an Intel i9-13900K, decode excluded (ms per frame):

| | 640x360 | 1280x720 |
|---|---|---|
| **InstantStab** | 4.5 | **7.0** |
| vidgear Kalman | 2.9 | 10.1 |
| vidgear (default mode) | 3.1 | 10.3 |
| FFmpeg deshake | 3.1 | 10.3 |

NNDVS was not timed here; its paper reports about 26 ms per 640x360 frame without naming the inference hardware.
InstantStab was timed with OpenCV 4.6, the vidgear arms with OpenCV 5.1 (each method's own environment). On-device Jetson / Pi timing: `make transfer` and `make device-run`
([tools/device_timing/](tools/device_timing/README.md)).

What it shows:

- **Among zero-delay methods**, InstantStab is best on MotionStab, beating NNDVS by 6.6 points on average
  (95% CI 4.7 to 8.3). On NUS it ties vidgear Kalman (mean difference -0.9 points, CI -3.3 to +1.7) while keeping
  more of the picture (96% vs 92%). vidgear Kalman breaks down on zooming clips (MotionStab Zooming median -191%);
  InstantStab does not.
- **Methods allowed to wait** remove more shake: vidgear's default mode (25 frames, ~0.8 s of delay) on NUS, and
  libvidstab, which reads the whole video first. Neither can run with zero delay.
- **Fast turns (QuickRotation)** are InstantStab's weak spot on both datasets (about 0% shake removed).

Terms: **shake removed** is the share of high-frequency camera shake gone (0% = unchanged, negative = worse).
**Clips made worse** counts clips with negative shake removed. **Image kept** is the share of the original
picture still visible. **Black border** is the share of the output that is black fill.

<details>
<summary>Shake removed per category (median)</summary>

MotionStab:

| Method | Regular | Crowd | Parallax | QuickRotation | Zooming |
|---|---|---|---|---|---|
| **InstantStab** | 77.3% | 71.1% | 70.4% | -1.7% | 43.4% |
| NNDVS | 65.4% | 59.2% | 56.9% | 2.0% | 42.3% |
| vidgear Kalman | 70.6% | 65.9% | 66.0% | 6.4% | -190.7% |
| FFmpeg deshake | 26.3% | 22.5% | 23.1% | -5.2% | -18.0% |
| vidgear (default mode) | 80.0% | 71.1% | 71.1% | 42.4% | -170.5% |
| libvidstab (offline) | 93.6% | 85.0% | 85.2% | 53.7% | 86.6% |
| Steady original | 93.4% | 79.7% | 78.5% | 6.4% | 92.5% |

NUS:

| Method | Regular | Crowd | Parallax | QuickRotation | Running | Zooming |
|---|---|---|---|---|---|---|
| **InstantStab** | 53.5% | 25.3% | 30.9% | -1.5% | 40.1% | 33.0% |
| vidgear Kalman | 53.0% | 32.6% | 35.8% | 3.8% | 47.2% | 20.3% |
| FFmpeg deshake | 11.1% | -2.6% | 1.6% | -9.7% | 10.8% | -0.8% |
| vidgear (default mode) | 66.2% | 44.9% | 47.3% | 20.9% | 62.3% | 35.2% |
| libvidstab (offline) | 78.8% | 58.2% | 62.7% | 35.0% | 78.9% | 58.7% |

</details>

Both datasets were also used while developing InstantStab, so these are in-distribution results, not a held-out
test. Settings: FFmpeg deshake with defaults and black edges; vidgear 0.4.0 defaults (its default mode drops the
first frame of each video, which the benchmark puts back unchanged to keep frames aligned); libvidstab two-pass,
smoothing 30. Protocol: [configs/experiments/benchmark_external.yaml](configs/experiments/benchmark_external.yaml).
Rebuild the example animations with `make readme-media`; the clip rule is the 2026-12-16 amendment in that protocol.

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
