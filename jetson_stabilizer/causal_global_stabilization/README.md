# Causal global similarity stabilization

**Start at [`pipeline.py`](pipeline.py).** It chooses the estimator and assembles one
stateful stream. [`frame_engine.py`](frame_engine.py) is the per-frame execution path.
The paper method uses the grid feature estimator with the optional foreground
and learned-feature branches disabled.

| Step | Implementation | What happens |
|---|---|---|
| 1 | [`feature_motion.py`](feature_motion.py) | Distributed Shi–Tomasi/LK tracks, RANSAC global similarity motion, confidence checks, phase fallback |
| 2 | [`causal_path.py`](causal_path.py) | Compose camera pose and smooth it using current and past frames |
| 3 | [`crop_constraint.py`](crop_constraint.py) | Limit correction to a source-valid crop and choose zoom |
| 4 | [`risk_control.py`](risk_control.py) | Attenuate the entire correction during sustained turning, path acceleration, or crop pressure |
| 5 | [`frame_engine.py`](frame_engine.py) | Apply one global affine warp and report frame metrics |

[`transform_geometry.py`](transform_geometry.py) holds the similarity transform
math. [`foreground_guard.py`](foreground_guard.py) is an optional live
background-consensus estimator. [`hybrid_features.py`](hybrid_features.py)
adds optional XFeat correspondences. These two are outside the frozen paper
method. For another project, import `Stabilizer` from `jetson_stabilizer`;
[`api.py`](../api.py) provides the public frame and video interfaces.
