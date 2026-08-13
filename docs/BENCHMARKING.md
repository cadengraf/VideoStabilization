# Benchmark protocol

## Reproduce the complete benchmark

```bash
make setup
make benchmark
```

MotionStab is downloaded from the official NNDVS release and validated for
paired `*-unstab.mp4` and `*-stab.mp4` files in all five categories. The manifest
and its hash are retained with the results.

The systems experiment uses the same real `Regular/0-unstab.mp4` workload for
all profiles. It records five repeats, warmup, raw per-frame CSVs, `tegrastats`,
`/usr/bin/time -v`, configuration hashes, power mode, L4T/JetPack context, and a
30-minute soak. Missing total-power rails remain blank.

The quality experiment renders the complete dataset once with JetsonStab Nano.
Identity and the paired stable recording are evaluated without rewriting them.
Every output is scored by the same independent registration implementation.

## Interpretation

Hardware throughput and power are Jetson-specific. Output quality is a dataset
property and should not be repeatedly recomputed on every board. Do not compare
paper values produced by a different metric implementation as though they were
head-to-head. Add an external method only by obtaining its official outputs for
the identical manifest and passing those outputs through this evaluator.

Report all repetitions, failures, registration coverage, input/config hashes,
and the dirty-tree flag. Keep system throughput separate from decode/encode and
camera delivery.

## Supplemental resolution and encoding study

```bash
make benchmark-system
```

This systems-only run uses controlled 480p, 720p, and 1080p scales of the same
prerecorded real clip. For each resolution it reports an algorithm-only path and
a path that writes the stabilized output. It also records an idle-power baseline
so incremental watts and joules per processed frame are not confused with total
board power. Report the controlled-upscale limitation explicitly.
