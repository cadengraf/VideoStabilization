# Research and benchmarking tools

The installed library excludes this folder. Start with `python benchmark.py
prepare|run|analyze --config configs/hardware/benchmark.yaml` for a matched Jetson
comparison. The code behind that command is
[`jetson/workflow.py`](jetson/workflow.py).

| Folder | Find here |
|---|---|
| [`jetson/`](jetson/) | Matched run, frozen source, hardware timing, telemetry, and risk ablation |
| [`paper/`](paper/) | Dataset manifests, rendering, quality metrics, baselines, held-out study, and manuscript assets |
| [`figures/`](figures/) | Saved-result plots and synchronized comparison videos |
| [`benchmark_synthetic.py`](benchmark_synthetic.py) | Deterministic method check used by `make check` |

Routine commands are listed by `make help`. The [benchmark guide](../../docs/guides/BENCHMARKING.md)
explains the data and hardware requirements. The actual stabilization stages are
in [`../causal_global_stabilization/`](../causal_global_stabilization/README.md).

For the current source snapshot, declared five-clip experiment and continuous
camera measurement, use the [research cycle guide](../../docs/research/NEXT_STEPS.md).
`research_cycle.py` freezes/verifies source, builds the experiment index, and
runs the pilot from the snapshot; `jetson/continuous_run.py` measures a single
uninterrupted frozen CLI process and retains its complete frame log.

`benchmark_objective.py` generates known camera motion and evaluates actual
rendered pixels through `synthetic_render_metrics.py`. It tests both foreground
guard modes and has no dependency on the stabilizer's reported correction.
See [automatic validation](../../docs/guides/OBJECTIVE_VALIDATION.md).
