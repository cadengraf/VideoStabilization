# Paper workspace

The manuscript is wired to generated results. Do not manually copy numbers into
`main.tex`.

## Full output-based evaluation

From the repository root:

```bash
nohup bash scripts/run_paper_evaluation.sh \
  > paper-evaluation.log 2>&1 &

tail -f paper-evaluation.log
```

The default suite renders and evaluates identity, the paired stable reference,
the legacy causal baseline, TinyStab v6, and all three JetsonStab profiles. Set
`RESULT_DIR` to resume the same run. The publication run must use
`SPATIAL_STRIDE=1`, `MAX_FRAMES=0`, and `LIMIT=0` (the defaults).

After the run, link or copy only generated table/figure artifacts into
`paper/generated/` and preserve the complete timestamped result directory.

## Jetson systems table

On the Jetson, use one prerecorded input and run:

```bash
bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4
```

Copy the complete timestamped directory back. `paper-summary.md` is the systems
table; `paper-runs.csv`, raw frame CSVs, `tegrastats`, and resource logs are its
audit trail.

## Before submission

- Freeze a commit, environment, manifests, configs, and checksums.
- Add official baseline outputs; do not reimplement a baseline if official
  output/code is available.
- Run actual Jetson algorithm-only, encode-inclusive, live, and thermal-soak
  trials. Desktop FPS cannot fill the Jetson table.
- Add NUS, DeepStab, and an edge failure/recovery set; MotionStab alone is not
  enough for a broad paper claim.
- Complete the declared ablations and confidence calibration experiment.
- Inspect every failed registration and publish registration coverage.
- Run a blinded user study for local wobble and zoom discomfort if targeting a
  main vision venue.
- Replace every `\todoresult` only from frozen generated artifacts.
