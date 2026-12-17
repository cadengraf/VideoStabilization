# Documentation map

Start at the repository [README](../README.md) for the three everyday paths:
run an application, install the library, or build the paper.

## Current state

As of December 2026, decisions come from protocols declared in `configs/experiments/` and logged in the
[experiment index](research/EXPERIMENT_INDEX.md).

- **Default**: `instantstab` (InstantStab) everywhere: CLI, Python API and `config.yaml` (owner decision, 2026-12-17).
  The former default `jetson` (zero delay, 1.08 crop, foreground guard on) remains as an opt-in profile.
- **Confirmed opt-in profiles**:
  - `lookahead_100ms`: 7% less remaining shake on 858 fresh LaSOT clips.
  - `instantstab` (InstantStab, formerly `zero_delay_wide`): full frame with black borders, guard off (the guard-off
    choice was confirmed on 279 fresh clips, a small effect: 0.7% less shake left). Best zero-delay result on NUS: 29.1% median shake removed vs 2.4% for `jetson`
    (README benchmark, `configs/experiments/benchmark_readme_nus.yaml`). Against outside methods
    (`configs/experiments/benchmark_external.yaml`): beats NNDVS on 166/220 MotionStab clips (median 68.2% vs
    55.3%; MotionStab shake is synthetic); ties vidgear Kalman on NUS (29.1% vs 33.8% median, mean difference -0.9 [-3.3, +1.7]) with more image
    kept (96% vs 92%); trails methods with delay (vidgear default, 25 frames) and offline libvidstab.
  - `pi_zero`: low-compute version of `instantstab`, 2.7 ms per 640x360 frame on one desktop core (README benchmark
    timing run); real Pi speed not yet measured.
- **Tried and rejected**: dense optical flow (`motion.backend: dis`) and loosened motion-quality checks. Neither
  changed shake on 930 fresh clips (`configs/experiments/test_relaxed_gates_fresh.yaml`). Earlier rejections include
  the Kalman smoother pilot.
- **Evaluator fix (2026-12-14)**: `paper_metrics.geometric_coverage` (image kept / black border) used
  `cv2.intersectConvexConvex`, which gives wrong areas when frames nearly align; an untouched video read 78% instead
  of 100%. Fixed and tested. Coverage numbers from before this date, including the 0.95 coverage rule that kept the
  no-crop mode from becoming eligible (DeepStab 0.947), used the faulty function. Shake numbers were not affected.
- **Open**: InstantStab removes no shake on fast rotation (NUS QuickRotation median -1.5%); timing on the actual Jetson and Raspberry Pi Zero 2 W hardware (`make transfer` / `make device-run`).

[research/NEXT_STEPS.md](research/NEXT_STEPS.md) describes the November research cycle and is kept as a record.

## Guides

- [Jetson setup](guides/JETSON.md): camera/OpenCV setup and deployment notes.
- [Benchmarking](guides/BENCHMARKING.md): current and historical evaluation commands.
- [Method and library boundaries](guides/METHOD.md): stabilization stages and integration points.
- [Automatic ground-truth validation](guides/OBJECTIVE_VALIDATION.md): rendered-pixel checks, known motion and both foreground-guard modes.

## Research evidence

- [November 30 evaluation follow-up](research/ROADMAP_RUN.md).
- [Automatic known-motion results](research/OBJECTIVE_RESULTS.md): 32 runs, declared checks and measurement limitations.
- [November research cycle](research/NEXT_STEPS.md), [experiment index](research/EXPERIMENT_INDEX.md), and [five-paper literature review](research/LITERATURE_REVIEW.md).
- [Measured results](research/RESULTS.md) and [deployment selection](research/DEPLOYMENT_SELECTION.md).
- [Frozen Jetson run](research/FROZEN_JETSON.md), [causal baseline](research/CAUSAL_BASELINE.md), and [matched comparison procedure](research/RUN_CAUSAL_COMPARISON.md).
- [Lightweight evidence audit](research/LIGHTWEIGHT_EVIDENCE.md).

## Paper

- [Manuscript sources and build](paper/README.md).

The `results/` folder contains `videos/`, `outputs/`, and saved experiment runs;
the `datasets/` folder holds downloaded benchmark data. Their large data files
are ignored by Git. Saved source bundles and historical results carry their own provenance; the runtime
wheel contains only `jetson_stabilizer` and its installed profile.
