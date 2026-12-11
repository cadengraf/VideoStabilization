# Documentation map

Start at the repository [README](../README.md) for the three everyday paths:
run an application, install the library, or build the paper.

## Guides

- [Jetson setup](guides/JETSON.md): camera/OpenCV setup and deployment notes.
- [Benchmarking](guides/BENCHMARKING.md): current and historical evaluation commands.
- [Method and library boundaries](guides/METHOD.md): stabilization stages and integration points.
- [Automatic ground-truth validation](guides/OBJECTIVE_VALIDATION.md): rendered-pixel checks, known motion and both foreground-guard modes.

## Research evidence

- [November 30 evaluation follow-up](research/ROADMAP_RUN.md).
- [Automatic known-motion results](research/OBJECTIVE_RESULTS.md): 32 runs, declared checks and measurement limitations.
- [Current research cycle](research/NEXT_STEPS.md), [experiment index](research/EXPERIMENT_INDEX.md), and [five-paper literature review](research/LITERATURE_REVIEW.md).
- [Measured results](research/RESULTS.md) and [deployment selection](research/DEPLOYMENT_SELECTION.md).
- [Frozen Jetson run](research/FROZEN_JETSON.md), [causal baseline](research/CAUSAL_BASELINE.md), and [matched comparison procedure](research/RUN_CAUSAL_COMPARISON.md).
- [Lightweight evidence audit](research/LIGHTWEIGHT_EVIDENCE.md).

## Paper

- [Manuscript sources and build](paper/README.md).

The `results/` folder contains `videos/`, `outputs/`, and saved experiment runs;
the `datasets/` folder holds downloaded benchmark data. Their large data files
are ignored by Git. Saved source bundles and historical results carry their own provenance; the runtime
wheel contains only `jetson_stabilizer` and its installed profile.
