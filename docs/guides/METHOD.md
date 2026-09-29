# Causal global similarity stabilization

Start in [`jetson_stabilizer/causal_global_stabilization/pipeline.py`](../../jetson_stabilizer/causal_global_stabilization/pipeline.py).
It assembles the stages for one stream. [`frame_engine.py`](../../jetson_stabilizer/causal_global_stabilization/frame_engine.py)
runs the stages on each frame and renders the output. The
[method folder map](../../jetson_stabilizer/causal_global_stabilization/README.md) links directly to
all stage implementations.

1. [`feature_motion.py`](../../jetson_stabilizer/causal_global_stabilization/feature_motion.py) estimates a global
   similarity transform with distributed Shi–Tomasi/LK tracks, RANSAC,
   confidence checks, and phase fallback.
2. [`causal_path.py`](../../jetson_stabilizer/causal_global_stabilization/causal_path.py) composes the
   camera path and applies causal smoothing.
3. [`crop_constraint.py`](../../jetson_stabilizer/causal_global_stabilization/crop_constraint.py) projects the correction
   into a source-valid crop budget.
4. [`risk_control.py`](../../jetson_stabilizer/causal_global_stabilization/risk_control.py) can attenuate a harmful
   global correction during deliberate motion or crop pressure.
5. [`frame_engine.py`](../../jetson_stabilizer/causal_global_stabilization/frame_engine.py) applies one affine warp
   and returns telemetry. [`transform_geometry.py`](../../jetson_stabilizer/causal_global_stabilization/transform_geometry.py)
   contains shared transform math.

[`foreground_guard.py`](../../jetson_stabilizer/causal_global_stabilization/foreground_guard.py) adds a live
background-consensus guard. [`hybrid_features.py`](../../jetson_stabilizer/causal_global_stabilization/hybrid_features.py)
can add optional XFeat correspondences. The frozen paper estimator disables both.

Applications should use the public [`api.py`](../../jetson_stabilizer/api.py),
which exposes `Stabilizer` for caller-supplied frames and `stabilize_video` or
`StabilizedCapture` for file/camera I/O. Keep one `Stabilizer` per stream because
trajectory, crop, and risk state span frames. `capture.py`, `cli.py`, and
`config.py` are integration code rather than stabilization stages.

The method uses CPU OpenCV for motion, smoothing, and warp. Jetson capture and
encoding may use multimedia hardware. A single global transform cannot undo
parallax or rolling shutter; fast deliberate rotation remains a measured
failure. See [deployment selection](../research/DEPLOYMENT_SELECTION.md).
