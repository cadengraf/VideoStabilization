# Documentation map

Start at the repository [README](../README.md) for the three everyday paths:
run an application, install the library, or build the paper.

## Current state

As of December 2026, decisions come from protocols declared in `configs/experiments/` and logged in the
[experiment index](research/EXPERIMENT_INDEX.md).

- **Shipped default**: the `jetson` profile (zero delay, 1.08 crop, foreground guard on).
- **Confirmed opt-in profiles**:
  - `lookahead_100ms`: 7% less remaining shake on 858 fresh LaSOT clips.
  - `zero_delay_wide`: full frame with black borders, guard off. Confirmed on 279 fresh clips.
  - `pi_zero`: low-compute version of `zero_delay_wide`, 2.9 ms per frame on one desktop core.
- **Tried and rejected**: dense optical flow (`motion.backend: dis`) and loosened motion-quality checks. Neither
  changed shake on 930 fresh clips (`configs/experiments/test_relaxed_gates_fresh.yaml`). Earlier rejections include
  the Kalman smoother pilot.
- **Open**: timing on the actual Jetson and Raspberry Pi Zero 2 W hardware (`make transfer` / `make device-run`).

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
