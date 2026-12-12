# Automatic known-motion results — 2026-11-11

The complete suite evaluated eight generated planar scenarios, two random seeds and both foreground-guard modes: **32 runs, 7,680 method frames**.
**26 passed, 6 failed declared checks, 0 were inconclusive.** The full numerical contract therefore does not pass.

The current deployment method/configuration was not changed. Every final run passed its sampled known-correct rendering control. Matching, content, motion and recovery were measured from output pixels; no reported correction matrix was used.

| Scenario | Guard off, seeds 73 / 137 | Guard on, seeds 73 / 137 |
|---|---|---|
| stationary_shake | fail / pass | fail / pass |
| pan_shake | pass / pass | pass / pass |
| deliberate_turn | pass / pass | pass / pass |
| moving_foreground | pass / pass | pass / pass |
| motion_blur | fail / fail | pass / pass |
| feature_blackout | pass / pass | pass / pass |
| already_steady | pass / pass | pass / pass |
| scene_cut | fail / pass | fail / pass |

## What the failed checks mean

All six flags came from the held-out ORB correspondence residual limit of 4 pixels. Shake reduction, intended motion, target-path error, global anisotropy, image fidelity, content, registration coverage and recovery checks passed in these runs.
A large correspondence residual can indicate deformation or an incorrect descriptor match/localization. These flags are **not proof of visible deformation**. They remain failed checks; the thresholds were not loosened to create a pass.

| Scenario / seed / guard | Held-out residual p95 px | Known-correct control px | Aligned PSNR p05 dB |
|---|---:|---:|---:|
| stationary_shake / 73 / off | 35.583 | 2.394 | 26.231 |
| stationary_shake / 73 / on | 40.769 | 2.394 | 26.423 |
| motion_blur / 73 / off | 9.927 | 2.026 | 37.324 |
| motion_blur / 137 / off | 13.639 | 2.013 | 37.711 |
| scene_cut / 73 / off | 21.744 | 2.140 | 25.298 |
| scene_cut / 73 / on | 32.030 | 2.140 | 24.591 |

## Evidence and reproducibility

- [Declared protocol](../../configs/experiments/objective_validation.yaml): engineering limits, not publication standards.
- [Frozen source](../../results/objective_validation_20261111/reference_v4/freeze.json).
- [Full report](../../results/objective_validation_20261111/evaluation_v4/report.md), [decision](../../results/objective_validation_20261111/evaluation_v4/decision.json), [per-case results](../../results/objective_validation_20261111/evaluation_v4/results.json), and [request / hashes](../../results/objective_validation_20261111/evaluation_v4/request.json).
- [How to run and interpret the suite](../guides/OBJECTIVE_VALIDATION.md).

Observer-development runs are retained with invalidation/supersession notes. The final calibration sampling covers the complete blur cycle and every scene start/recovery boundary. All 32 generated input and method-output stream hashes match the previous complete run; only the oracle calibration schedule changed. The acceptance-limit file is byte-identical across these runs.

Verification: 25 unit tests passed, including the ideal-render and corruption controls; legacy synthetic regression passed with guard off and on; source/configuration and result hashes were checked. No public evaluation dataset was opened by this suite. This validates generated planar cases, not human preference, real-video generalization, encoder behavior or Jetson deadlines.

The next automated measurement task is to validate/refine the local-deformation observer so incorrect descriptor correspondences can be distinguished from actual pixel deformation. Keep the six flags visible until that distinction is established; do not change the stabilizer simply to satisfy an unreliable proxy.
