# VideoStabilization

Lightweight OpenCV video stabilization experiments with Jetson-friendly live capture
paths and offline comparison scripts.

## Paper-oriented live experiments

`jetson_stabilization.py` is the main real-time pipeline. It estimates motion on a
small grayscale frame, smooths the virtual camera path, and warps the full frame.
Edit `jetson_config.yaml`, then run:

```bash
python jetson_stabilization.py
```

To use a different config file:

```bash
python jetson_stabilization.py my_experiment_config.yaml
```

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
