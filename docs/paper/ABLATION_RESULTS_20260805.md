# Component ablations (frozen run 2026-08-05)

All seven configurations completed all 220 videos. Each ablation changes one
choice from the balanced configuration.

| Configuration | Stability | HF reduction | FOV | Distortion | Correlation |
|---|---:|---:|---:|---:|---:|
| Full | 0.432 | 31.36% | 0.943 | 0.967 | 0.979 |
| No forward/backward check | 0.433 | 31.43% | 0.943 | 0.966 | 0.979 |
| No phase fallback | 0.425 | 31.29% | 0.943 | 0.966 | 0.979 |
| Fixed cutoff | 0.430 | 29.53% | 0.943 | 0.967 | 0.979 |
| No crop projection | 0.440 | 46.15% | 0.943* | 0.965 | 0.979 |
| Single feature bucket | 0.430 | 30.78% | 0.943 | 0.966 | 0.979 |
| 256x144 estimator | 0.430 | 30.83% | 0.943 | 0.966 | 0.979 |

`*` The conventional FOV metric is scale-only and cannot detect reflected
borders caused by excessive correction translation/rotation. The separate
polygon-based evaluation below measures that cost.

## Crop-projection coverage

| Configuration | Mean valid output | Mean per-video minimum | Mean retained source | Mean per-video minimum retained source |
|---|---:|---:|---:|---:|
| Full projection | 99.998% | 99.751% | 89.016% | 87.436% |
| No projection | 99.237% | 94.732% | 88.336% | 84.280% |

Projection improves mean valid-output coverage by 0.761 percentage points, CI
`[0.625, 0.899]`, and average per-video minimum coverage by 5.019 points, CI
`[4.561, 5.504]`. It also improves average per-video minimum retained-source
area by 3.156 points, CI `[2.756, 3.564]`. All six geometric comparisons have
Holm-adjusted `p=0.00006`.

The cost concentrates in QuickRotation. Without projection, that category has
97.39% mean valid coverage and 88.75% average per-video minimum coverage; the
worst observed frame falls to 85.31%. With projection, QuickRotation mean
coverage is 99.998% and its average per-video minimum is 99.76%.

## Paired conclusions

- Removing forward/backward tracking changes no output metric significantly on
  this dataset. It may be removed from the fastest deployment profile, but a
  blur/occlusion stress set is needed before claiming no reliability cost.
- Removing phase fallback lowers conventional stability by 0.0062, CI
  `[-0.0098, -0.0029]`, Holm-adjusted `p=0.00988`. Its HF diagnostic difference
  is not significant. Phase fallback therefore has modest evidence of value.
- Replacing the confidence/derivative-responsive cutoff with a fixed cutoff
  loses 1.83 HF-reduction points, CI `[-2.14, -1.53]`, adjusted `p=0.0003`,
  `dz=-0.797`. This is the strongest clean component effect.
- A single feature bucket loses 0.58 HF points, CI `[-0.84, -0.35]`, adjusted
  `p=0.0003`. Spatial distribution helps, though its aggregate effect is small.
- Reducing the estimator from 320x240 to 256x144 loses 0.53 HF points, CI
  `[-0.80, -0.27]`, adjusted `p=0.00135`. This quantifies the small quality cost
  available for a Jetson speed trade-off.
- Disabling crop projection gains 14.78 HF points, CI `[12.36, 17.07]`, at the
  cost of 5.02 percentage points of average worst-frame valid coverage and 3.16
  points of average worst-frame retained source area. Crop projection therefore
  enforces a real reliability/FOV contract rather than merely altering the
  conventional scale-only FOV score.

QuickRotation remains negative for 42/44 videos in the full, no-FB, no-phase,
fixed-cutoff, single-bucket, and low-resolution configurations. Crop projection
is not the sole cause of that failure: even without projection the category mean
is -1.69%, with 28/44 negative videos. A rotation-specific planner or motion
model is still required.
