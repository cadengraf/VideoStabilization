# JetsonStab

[![Tests](https://github.com/cadengraf/VideoStabilization/actions/workflows/tests.yml/badge.svg)](https://github.com/cadengraf/VideoStabilization/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

JetsonStab is a causal, CPU/OpenCV video stabilizer for NVIDIA Jetson. It uses
one globally coherent similarity warp: no neural checkpoint, mesh deformation,
or adaptive zoom breathing is required by the default method.

## Deployment version

This branch selects classical tracking, risk-aware correction, and legacy
smoothing. Coherence and learned tracking are disabled by default. Experimental
controller and benchmark development remains on the `tiny_stab` branch.

## Run it

```bash
make setup
python3 main.py
```

There is one application entry point and one readable root configuration:
[config.yaml](config.yaml). Set `capture.source` to a video path, camera index
such as `0`, `/dev/video2`, or an RTSP URL, then run the same command. No flags
are required. The default records `outputs/stabilized.mp4`, writes per-frame
telemetry to `outputs/metrics.csv`, and shows a raw/stabilized preview.

For the default prerecorded-video example:

```bash
cp /path/to/video.mp4 videos/input.mp4
python3 main.py
```

For a webcam, change only this line and run `python3 main.py` again:

```yaml
capture:
  source: 0
```

## Use it from another Python project

Install the checkout into the active environment. Jetson should use a virtual
environment created with `--system-site-packages` so JetPack's OpenCV and its
camera/GStreamer support remain available. A desktop can install the OpenCV
extra:

```bash
python -m pip install -e .             # Jetson / existing OpenCV
python -m pip install -e ".[desktop]" # desktop without OpenCV
```

For frames coming from any application, keep one `Stabilizer` per stream:

```python
from jetson_stabilizer import Stabilizer

stabilizer = Stabilizer()  # risk-aware profile + live foreground guard
stable_frame = stabilizer(frame, timestamp=camera_timestamp)

# Full telemetry is available when needed:
result = stabilizer.process_result(next_frame, timestamp=next_timestamp)
print(result.motion.confidence, result.zoom, result.risk_active)
```

The webcam wrapper deliberately follows OpenCV's `(ok, frame)` contract:

```python
from jetson_stabilizer import open_webcam

with open_webcam(0, width=1280, height=720, fps=30) as camera:
    while True:
        ok, stable_frame = camera.read()
        if not ok:
            break
        consume(stable_frame)
```

Files use the same frame API and default profile:

```python
from jetson_stabilizer import stabilize_video

summary = stabilize_video("input.mp4", "stabilized.mp4")
print(summary.processing_fps)
```

Use `camera.last_raw_frame` and `camera.last_result` for the source image and
telemetry. Pass a config path, or dotted `overrides={"crop.min_zoom": 1.05}`,
when an application needs an explicit deployment variation.

The public API and `python3 main.py` also enable a lightweight foreground
guard by default. It balances features across image cells, gives equal votes to
independent tile-motion estimates, uses static corner tiles as background
anchors, and abstains when a nearby moving object is more plausible than camera
motion. Continuous USB-webcam autofocus is locked when the driver supports it
so a nearby hand cannot create lens-induced background scaling. Pass
`foreground_guard=False` only to reproduce the frozen paper engine exactly.
The paper evaluator constructs that engine directly, so this deployment guard
does not alter or retroactively claim the recorded paper results.

## How one frame moves through the method

```text
input frame
    │
    ├─ foreground-aware, spatially balanced motion estimation (live/API)
    │        or frozen grid motion estimation (paper reproduction)
    ▼
composed Sim(2) camera path
    ▼
confidence-responsive causal trajectory filter
    ▼
crop-feasible correction projection
    ▼
risk-aware global correction retention
    ▼
one full-resolution affine warp + telemetry
```

The code follows the same boundaries:

| Responsibility | Implementation |
|---|---|
| Assemble the ordered deployment stages | `jetson_stabilizer/pipeline.py` |
| Application, webcam, and file API | `jetson_stabilizer/api.py` |
| Live foreground/background consensus | `jetson_stabilizer/foreground.py` |
| Similarity-transform geometry | `jetson_stabilizer/geometry.py` |
| Feature detection, tracking, and global motion | `jetson_stabilizer/motion.py` |
| Unified scheduled XFeat/LK correspondences | `jetson_stabilizer/hybrid.py` |
| Causal camera-path filter | `jetson_stabilizer/trajectory.py` |
| Crop-feasible correction | `jetson_stabilizer/crop.py` |
| Harmful-correction controller | `jetson_stabilizer/risk.py` |
| Ordered state update and rendering | `jetson_stabilizer/engine.py` |
| Camera and encoded-output adapters | `jetson_stabilizer/capture.py` |
| Dataset and paper evaluation | `jetson_stabilizer/benchmarking/` |

`StabilizationPipeline.components` exposes the motion estimator, trajectory
filter, crop projector, and correction guard for inspection without coupling an
application to their internal state.

## Jetson acceleration boundary

The stabilization method currently runs in CPU OpenCV. The optional GStreamer
paths can use Jetson's dedicated decoder, converter, and H.264 encoder blocks;
they do not move Shi--Tomasi, LK tracking, RANSAC, filtering, or the affine warp
to CUDA. Keeping the small estimator on the CPU avoids per-frame device-copy
overhead. A future GPU version should first keep capture, warp, and encoding in
device memory end to end rather than accelerating isolated operations.

## Research workflow

The paper pipeline enforces dataset order and prints progress directly in the
terminal:

```bash
make benchmark          # controlled legacy/coherent controller ablation
make evaluate           # checks the gate; asks for DeepStab only after a pass
make dataset-deepstab   # then install the official held-out corpus once
make evaluate           # frozen DeepStab + external-baseline evaluation
make final-quality      # frozen candidate on all 220 MotionStab videos
make qualitative        # metric-selected success/failure comparison videos
make jetson             # complete fixed-clock Jetson systems run
make jetson-risk-ablation # same-clip risk off/on overhead
make paper              # validate artifacts and compile the final PDF
```

`make evaluate` first verifies the frozen candidate and protocol hashes. It
cannot inspect or download DeepStab after a failed development run. After a
pass, it evaluates DeepStab once and runs the external two-pass libvidstab
implementation through the identical output evaluator. NUS is recorded as
spent test data and is never used for tuning.

The full-warp risk controller passed the measured development and held-out
quality criteria; see [results](docs/RESULTS.md).

## Other commands

| Command | Purpose |
|---|---|
| `make dataset` | Download or validate MotionStab |
| `make views` | Render one comparison video per MotionStab category |
| `make test` | Unit and deterministic synthetic tests |
| `make check` | Full local CI check |
| `make jetson-risk-ablation` | Paired same-clip controller overhead |

The offline commands never open a camera. `make setup` uses JetPack's system
OpenCV when available. Only `python3 main.py` reads the source selected in
`config.yaml`; the research commands use their explicit dataset manifests.

## Method and limitations

The estimator uses grid-distributed Shi–Tomasi features, pyramidal LK,
forward/backward consistency, RANSAC quality gates, and a phase-correlation
fallback. It composes similarity transforms, filters the camera path causally,
detects deliberate turns, constrains correction to the crop budget, and logs
confidence, crop pressure, timing, and risk-controller activation.

Live logs and `outputs/metrics.csv` report `feature_detection_ms` separately
from LK tracking, model fitting, XFeat extraction/matching, phase fallback,
total motion-path work, and the final warp. Feature detection here means the
grid-distributed Shi--Tomasi call.

### Unified XFeat/classical experiment

The optional hybrid is one estimator, not two stabilizers with a fallback.
XFeat extracts descriptors every frame (with the previous extraction cached).
Confidence-ranked MNN correspondences are checked against nearby LK
displacement, deduplicated, and merged with the classical tracks before
exactly one global similarity fit.
There is no classical-versus-learned model switch. The one fitted motion then
continues through the same trajectory, crop, risk, and rendering stages.

Install the GPU-enabled Python package from a sibling `xfeat-flow` checkout
with `make hybrid-setup`, then set `hybrid.enabled: true` in `config.yaml` and
run the usual `python3 main.py`. If the checkout is elsewhere, use
`make hybrid-setup XFEAT_FLOW=/path/to/xfeat-flow`. `top_k` controls how many
XFeat descriptors participate and is the primary speed/quality control; the
initial candidate is `128`. Strict CUDA mode fails instead of silently
benchmarking a CPU backend. On Jetson, the
first TensorRT inference may take several minutes while it builds the cached
device-specific engine.

`make hybrid-pareto` evaluates classic plus continuous XFeat budgets 64, 96,
128, 192, and 256 on all 44 MotionStab QuickRotation videos and writes one
Pareto table.

The default deployment profile keeps this experimental hybrid disabled because
the measured QuickRotation Pareto sweep reduced speed without improving
stability. It uses classical LK, a constant 1.08 crop, and the risk-aware
controller. Sustained signed motion is separated from alternating jitter before
the smoothing cutoff is raised. During a fast turn, the controller can
attenuate the complete global Sim(2) warp toward identity when correction would add jitter;
this removes rather than adds crop zoom.

## Repository layout

```text
configs/             deployment and research-candidate profiles
jetson_stabilizer/   public API, readable pipeline, method, and evaluator
tests/               unit and regression tests
docs/                protocol, results, Jetson notes, and manuscript
config.yaml          single human-editable application configuration
main.py              zero-argument video, camera, or stream entry point
benchmark.py         zero-argument development benchmark
dataset.py           zero-argument MotionStab setup
```

See the [benchmark protocol](docs/BENCHMARKING.md), [measured results](docs/RESULTS.md),
and [Jetson setup](docs/JETSON.md). Released under the [MIT License](LICENSE).
