# Evaluation follow-up, 2026-11-30

## Known-motion geometry

The landmark protocol preserves the original scenes and all other engineering
limits. It tracks background probes at known fixture locations, fits a global
similarity on one subset, and checks the withheld subset. The ORB correspondence
residual remains in the artifacts. Tests cover deliberate local deformation,
blur, and incorrect ORB correspondence residuals.

The initial 12-run [replay](../../results/roadmap_20261130/objective-first/report.md)
includes all six former geometry flags. The frame hashes match the original
runs. The six landmark residuals range from 0.095 to 0.169 px against the
declared 4 px limit. Their original ORB residuals ranged from 9.927 to 40.769 px.
The [original report](OBJECTIVE_RESULTS.md) retains the 26/32 decision for its
protocol.

The [full frozen replay](../../results/roadmap_20261130/objective-full/report.md)
passed 32/32 runs and all known-correct controls. All 32 input and output stream
hashes and every shared quality metric match the original evaluation. The
largest landmark residual was 0.174 px.

## QuickRotation

The [same-frame comparison](../../results/roadmap_20261130/rotation-full/report.md)
covers all 44 clips. All five arms used the same decoded source frames and
were scored before encoding. The independent evaluator estimates frame-to-frame
homographies, projects each to a local similarity at the center, and composes
those similarities. The table retains the legacy additive scores for comparison.

| Arm | Composed HF reduction | Mean clip p95 motion spike | Retained source area |
|---|---:|---:|---:|
| Raw | 0.00% | 13.00 px | 100.00% |
| Zoom only 1.08 | −7.69% | 14.06 px | 85.76% |
| Stabilized 1.08 | −5.44% | 21.52 px | 86.28% |
| Zoom only 1.04 | −3.71% | 13.23 px | 92.47% |
| Stabilized 1.04 | −1.72% | 14.40 px | 92.71% |

Changing stabilized zoom from 1.08 to 1.04 gained 3.72 points
(paired 95% bootstrap interval 2.35 to 4.96 points) and improved 41/44 clips
with the composed evaluator. The zoom-only arms help account for magnification.
The crop and motion trade-offs observed on the other MotionStab categories in
the [full-corpus zoom comparison](../../results/zoom104-full/MotionStab/paired_table.csv)
still support keeping 1.08 as the default.

At 1.08, 77.0% of top-spike windows overlapped a reset, versus 14.0% of all
registered windows. Crop attenuation below 0.95 occurred in 90.3% versus 46.8%.
Phase-fallback overlap was 48.7% versus 8.9% when including foreground and
ordinary phase paths. The earlier report's phase row counts only the ordinary
phase path. These overlaps include all three frames used in each acceleration
sample and are descriptive. [Expanded event counts](../../results/roadmap_20261130/rotation-event-review.json)

## Reset-grace pilot

A two-frame zero-step grace after ambiguous foreground rejection cut p95
motion spikes by 22.17% on average across clips 27 and 28. Mean composed HF
reduction fell 0.77 points. Regular, Crowd and Zooming controls met the HF
noninferiority gate and all clips met the coverage gate. The candidate missed
the declared +2-point QuickRotation HF gate. The experimental changes are in
the source snapshot attached to the pilot. The deployment profile remains
the existing baseline. [Pilot decision](../../results/roadmap_20261130/grace-pilot/decision.json)

## DAVIS validation split

The [profile and evaluator](../../results/roadmap_20261130/deployment-reference/freeze.json)
were frozen before scoring all 30 sequences in the local DAVIS 2017 validation
split. The split contributed 1,999 frames. The source JPEGs were packed into
lossless videos at a declared 30 FPS, and every decoded frame matched the
original pixels. There were no capture timestamps or stabilization targets in
the inputs used for this run. [Input manifest](../../results/roadmap_20261130/davis-inputs/manifest.json)

Against raw input, the median composed HF reduction was −0.20% at 1.08 and
+1.48% at 1.04, with improvements on 15/30 and 16/30 clips respectively.
At each matching zoom, stabilization beat the zoom-only control on 22/30
and 20/30 clips. The paired mean intervals against raw include zero at both
settings. [Paired comparisons](../../results/roadmap_20261130/davis-paired-results.json)

The 1.08 mean of −29.85% is sensitive to `drift-chicane`. That clip
scored −806.80% stabilized and −502.11% with zoom alone. Applying the exact
1.08 zoom to the estimated raw path would predict −2.22% for the zoom-only
score. The gap shows that independent re-registration is sensitive to the
change in visible content even with a registration reported on every frame.
The full sample remains in the report. [Per-clip scores](../../results/roadmap_20261130/davis-val/per_video.csv)

## Live Jetson

Both 45-frame desktop harness runs completed. Live camera latency and
board-power measurements are deferred to a Jetson session. [Live procedure](NEXT_STEPS.md#run-on-the-jetson)
