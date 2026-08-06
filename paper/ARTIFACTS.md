# Paper artifact retention

The manuscript depends on the compact CSV, JSON, table, and figure artifacts in
`results/` and `paper/generated/`. Multi-gigabyte rendered benchmark videos are
intermediate products: the manifests and runner scripts can regenerate them from
the source datasets.

Required baselines are limited to:

- `opencv_methods/jetson_stabilization.py` with `jetson_fast_config.yaml`
- `TinyStab/main.py` with `tinystab_real_motion_v6_mixed_data.pt`

The independent metrics, paired comparisons, statistical summaries, and logs
must be retained. A cleanup may remove rendered `videos/` directories only after
confirming that the corresponding compact artifacts and input manifests exist.
