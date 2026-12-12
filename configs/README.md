# Configs

| Folder | Contents |
|---|---|
| `hardware/` | Device and benchmark settings: `benchmark.yaml` (matched Jetson runs, used by `make benchmark*`), `jetson_nano.yaml`, `jetson_balanced.yaml`, `jetson_risk_aware.yaml`, `jetson_orin_quality.yaml` |
| `experiments/` | Declared experiment protocols. Each file states the arms, data, statistic and decision rule, and was written before its experiment ran. Results are logged in [docs/research/experiment_registry.json](../docs/research/experiment_registry.json) |

Common experiment prefixes:

- `dev_`: development check, on MotionStab / DeepStab
- `test_`: confirmatory test on fresh data
- `diagnostic_`: descriptive, post-hoc analysis
- `objective_`: known-motion synthetic suite
- `confirm_`, `guard_`, `combo_`, `rescore_`, `research_pilot_`, `development_`: earlier protocols, kept as part of the record

Deployment settings for the app are **not** here. They are the installed profiles in
[jetson_stabilizer/profiles/](../jetson_stabilizer/profiles/) and the root [config.yaml](../config.yaml).
