# Manuscript workspace

The manuscript and frozen historical tables live here so the public repository
still preserves its research audit trail. They are documentation, not separate
stabilizer implementations.

New complete results are generated with:

```bash
python3 dataset.py
python3 benchmark.py
```

The resulting directory contains the hardware table, complete MotionStab
quality evaluation, paired statistics, figures, raw per-frame data, telemetry,
hashes, and logs. Only values from a frozen result directory should enter the
manuscript.

External-paper comparisons require official outputs on the identical manifest
and the identical evaluator. Published numbers computed under a different
protocol are context, not a direct experimental comparison.
