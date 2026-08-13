# Low-jitter profile validation (2026-08-07)

This experiment evaluates the public Nano deployment profile after the
sustained-turn intent update and the fixed crop increase from `1.06` to `1.08`.
It uses all 220 paired MotionStab videos (85,466 frames), with the video as the
statistical unit. All videos rendered and registered successfully. Output videos
were reopened and scored by the same independent ORB/RANSAC evaluator as the
frozen 2026-08-03 paper run.

- Configuration SHA-256:
  `764a05d365e66f137f6e7b4b0461b0d42efafbcf2a0a7f9727f5f7347e64cf29`
- Source manifest SHA-256:
  `42ab2b7be31d5db4d30e2ffeffba96970edfcda40973a3dfb53cadef93d790d8`
- Registration coverage: 100% for input temporal, output temporal, and spatial
  measurements.

## Aggregate result

| Profile | Stability | HF reduction | FOV | Distortion | Correlation |
|---|---:|---:|---:|---:|---:|
| Original Nano | 0.431 | 31.881% | 0.943 | 0.966 | 0.979 |
| Low-jitter Nano (`1.08`) | 0.437 | 38.425% | 0.926 | 0.965 | 0.977 |

Paired low-jitter minus original-Nano effects:

| Metric | Mean delta | Bootstrap 95% CI | Holm-adjusted p |
|---|---:|---:|---:|
| Stability | +0.00616 | [+0.00192, +0.01034] | 0.01160 |
| HF reduction | +6.545 points | [+5.698, +7.365] | <0.00005 |
| FOV | -0.01741 | [-0.01746, -0.01736] | <0.00005 |
| Distortion | -0.00154 | [-0.00294, -0.00004] | 0.03978 |
| Correlation | -0.00174 | [-0.00196, -0.00153] | <0.00005 |

The low-jitter mean HF reduction has a standalone video-bootstrap 95% interval
of [35.105%, 41.674%]. The change improves HF reduction on 165 of 220 videos.

## Category result

| Category | Videos | Original HF reduction | Low-jitter HF reduction | Delta | Positive outputs |
|---|---:|---:|---:|---:|---:|
| Crowd | 48 | 37.329% | 47.006% | +9.677 | 48/48 |
| Parallax | 44 | 33.599% | 44.349% | +10.750 | 44/44 |
| QuickRotation | 44 | -2.575% | -3.978% | -1.404 | 2/44 |
| Regular | 52 | 47.355% | 57.357% | +10.002 | 52/52 |
| Zooming | 32 | 43.578% | 44.953% | +1.375 | 32/32 |

## Interpretation

The extra constant crop substantially reduces ordinary residual jitter and does
not introduce adaptive-zoom breathing. It is not a solution for abrupt camera
turns: QuickRotation remains negative on 42 of 44 videos and becomes worse on
average. The paper must therefore present this as a stability--FOV operating
point and retain QuickRotation as a named failure case.

The comparison to the 2026-08-03 profile is a compound deployed-profile update:
that baseline predates both the crop change and sustained-turn intent logic. A
five-video one-factor check isolated the crop and found that `1.08` improved HF
reduction in Crowd, Parallax, Regular, and Zooming while worsening the sampled
QuickRotation clip. A full one-factor crop ablation should be retained if a
reviewer-facing causal claim about the crop alone is required.
