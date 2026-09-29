# Local results

`outputs/` contains generated application videos, metrics, and comparison views.
`videos/` holds input clips for the application. Both stay inside `results/`.

The remaining experiment folders are retained evidence: `submission/` and
`study/heldout/` feed the manuscript quality tables; `system_20260831_135108/`
and `system_risk_ablation_20260831_142949/` feed Jetson tables;
`mesh_nus_fresh_20260824_101032/`, `planner_quickrotation_20260817_092552/`,
`risk_motionstab_development_20260825/`, and selected `study/development/runs/`
record the reported candidate decisions. `visual_comparisons/` and
`lightweight_audit/` retain review material. `hybrid_pareto/` retains the
optional learned-feature comparison tables. Historical hybrid and early-risk
rendered videos were pruned; their metrics and manifests remain. Saved paths are kept stable for provenance.

All result data is ignored by Git. To regenerate the corrected plots from saved
source-checked results, run:

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.figures.visualize_results
```
