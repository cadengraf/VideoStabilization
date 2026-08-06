# JetsonStab video stabilization

Publication evaluation and the manuscript scaffold are documented in
[`paper/README.md`](paper/README.md) and [`PAPER_PROTOCOL.md`](PAPER_PROTOCOL.md).

This repository now contains a reliable, Jetson-oriented stabilization path in
`jetson_stabilizer/`. It uses confidence-gated global motion, correctly composed
camera trajectories, timestamp-aware causal smoothing, and a crop budget that
prevents the stabilizer from hiding invalid output behind repeated borders.

The older OpenCV and TinyStab scripts remain available as research baselines.
TinyStab is not the recommended live path: its existing checkpoints are weak on
rotation, and the original inference code has incompatible PyTorch/OpenCV
transform conventions.

## Run it on a webcam

From the repository root:

```bash
python -m jetson_stabilizer --config configs/jetson_balanced.yaml
```

The default opens camera `0` and shows raw/stabilized views side by side. Press
`q` or `Esc` in the preview window to stop.

For a specific V4L2 device:

```bash
python -m jetson_stabilizer \
  --config configs/jetson_balanced.yaml \
  --source /dev/video0 --backend v4l2
```

For Jetson Nano or a constrained power mode:

```bash
python -m jetson_stabilizer --config configs/jetson_nano.yaml
```

For stronger correction on an Orin NX/AGX, with a larger estimator and crop
budget:

```bash
python -m jetson_stabilizer --config configs/jetson_orin_quality.yaml
```

For a Jetson CSI camera, using JetPack's GStreamer-enabled OpenCV:

```bash
python -m jetson_stabilizer --config configs/jetson_csi.yaml
```

Check the installed capture/acceleration capabilities first:

```bash
python -m jetson_stabilizer --diagnose
```

If that reports `OpenCV GStreamer: NO`, CSI and NVIDIA hardware-encoder
pipelines will not work. On Jetson, use the JetPack/system OpenCV build rather
than replacing it with the PyPI OpenCV wheel. See [JETSON.md](JETSON.md).

## Record and measure a run

```bash
python -m jetson_stabilizer \
  --config configs/jetson_balanced.yaml \
  --metrics results/webcam.csv \
  --output results/webcam.mp4
```

The CSV records estimator acceptance and confidence, feature geometry, scene
cuts, capture drops, composed raw/planned paths, correction, crop zoom,
valid-pixel ratio, stage timing, and capture-to-output latency.

Summarize the run:

```bash
python -m tools.summarize_metrics results/webcam.csv \
  --width 1280 --height 720
```

## Why this path is more reliable

- Spatially balanced Shi–Tomasi features prevent one textured region from
  monopolizing motion estimation.
- Pyramidal LK, forward/backward checks, and RANSAC are gated by inlier count,
  inlier ratio, spatial coverage, residual error, and physical motion limits.
- Phase correlation provides a translation fallback when feature geometry is
  rejected.
- Scene cuts reset state explicitly; failed estimates are visible in metrics.
- Full 3×3 similarity matrices are composed and inverted. Translation and
  rotation are not accumulated by component-wise addition.
- The virtual path uses real frame timestamps, so behavior is not tied to an
  assumed frame rate.
- Correction is reduced when the configured maximum zoom cannot cover it.
  Every output reports its exact valid-pixel ratio.
- Latest-frame threaded capture bounds live latency, while file input remains
  deterministic and does not drop frames.

The production profile intentionally uses global similarity motion. That is
fast and robust on edge devices, but it cannot fully remove strong parallax,
rolling shutter, or independently moving foregrounds. Those cases require a
mesh/rolling-shutter model and substantially more compute.

## Tests and deterministic benchmark

```bash
python -m unittest discover -s tests -v
python -m tools.benchmark_synthetic --frames 240
python -m tools.benchmark_synthetic --frames 240 --moving-foreground --check
```

The synthetic benchmark has known translation and rotation, and reports motion
error, estimator acceptance, high-frequency trajectory reduction, valid-pixel
ratio, and processing throughput. It is a regression test—not a substitute for
public-dataset or Jetson measurements.

For the proposed evaluation, ablations, statistical treatment, and Jetson
power/thermal protocol, see [PAPER_PROTOCOL.md](PAPER_PROTOCOL.md).
For exact desktop throughput, manifest, and live-latency commands, see
[BENCHMARKING.md](BENCHMARKING.md).

Run the complete resumable desktop suite unattended with:

```bash
bash scripts/run_desktop_benchmarks.sh
```

## Configuration

Strict YAML validation catches misspelled options. The supplied profiles are:

- `configs/jetson_balanced.yaml`: 640×480/30 low-latency webcam profile.
- `configs/jetson_nano.yaml`: conservative 480p profile.
- `configs/jetson_orin_quality.yaml`: higher-quality, higher-cost Orin profile.
- `configs/jetson_csi.yaml`: CSI capture through NVIDIA GStreamer.

Command-line overrides include:

```bash
python -m jetson_stabilizer --help
python -m jetson_stabilizer --config configs/jetson_balanced.yaml \
  --source input.mp4 --backend file --no-preview \
  --output stabilized.mp4 --metrics stabilized.csv
```

Force a 30 FPS MJPEG webcam mode and a steady 4% crop:

```bash
python -m jetson_stabilizer --config configs/jetson_balanced.yaml \
  --source /dev/video0 --backend v4l2 \
  --width 640 --height 480 --fps 30 --fourcc MJPG \
  --no-adaptive-crop --zoom 1.04
```

## Legacy OpenCV experiments

`jetson_stabilization.py` is the main real-time pipeline. It estimates motion on a
small grayscale frame, smooths the virtual camera path, and warps the full frame.
It is retained as the pre-JetsonStab baseline. Edit `jetson_config.yaml`, then
run:

```bash
cd opencv_methods
python jetson_stabilization.py
```

To use a different config file:

```bash
python jetson_stabilization.py my_experiment_config.yaml
```

For the fastest Jetson-oriented starting point:

```bash
python jetson_stabilization.py jetson_fast_config.yaml
```

If the fast config cannot open your camera, edit `jetson_fast_config.yaml` and
change `backend: gst-usb-mjpeg` to `backend: v4l2` or `backend: raw-opencv`.
For maximum FPS after tuning, set `show_preview: false` and leave
`write_output: false`.

The default config is set up for a USB camera on `/dev/video0` with fixed zoom.
Fixed zoom is the best starting point because it avoids visible adaptive-crop
pumping while you tune the tracker.

Useful presets:

- `"preset": "low-latency"`: smallest estimator and shortest smoothing window.
- `"preset": "balanced"`: default real-time quality/speed tradeoff.
- `"preset": "stable"`: larger estimator and longer smoothing for stronger stabilization.

Paper-friendly metrics written per frame:

- FPS and stage timing: read, motion estimation, warp, preview.
- Feature quality: accepted tracks, affine inliers, inlier ratio, forward-backward error.
- Stabilization behavior: raw frame motion, applied correction, adaptive zoom.

Good ablations to report:

- Baseline: `"fb_check": false`, `"background_mask": false`, fixed zoom.
- Robust tracker: `"fb_check": true`, `"background_mask": true`.
- Crop policy: fixed `"zoom"` versus `"adaptive_zoom": true`.
- Adaptive crop smoothness: `"zoom_smoothing": 0.96` versus lower values.
- Latency/quality presets: `low-latency`, `balanced`, and `stable`.

These scripts are retained for reproduction and ablation. New deployment work
should use `python -m jetson_stabilizer`.

## TinyStab neural baseline

`TinyStab/train.py` trains the small affine network from ordinary videos by
sampling frames, adding synthetic affine shake, and learning the inverse warp.
Put videos in `TinyStab/train_videos/`, then run:

```bash
cd TinyStab
python train.py --config train_config.yaml
```

The default checkpoint path is `TinyStab/checkpoints/tinystab.pt`. To use it for
live/video stabilization, set this in `TinyStab/config.yaml`:

```yaml
weights: "checkpoints/tinystab.pt"
```

See `TinyStab/DATASETS.md` for dataset suggestions and public stabilization
data sources.

Do not use `tinystab_deepstab_paired_direct_v7.pt` as the production model.
Repository diagnostics show that it often increases residual motion. Retraining
the current direct affine regressor is not the critical path; a future neural
estimator should use Siamese features with explicit correlation and bounded
centered SE(2)/Sim(2) output.
