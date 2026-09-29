# Lightweight Jetson paper evidence

The archives support a useful 720p prerecorded operating point on the Orin
Nano Super. They do not yet establish superiority over external methods on
the same board or strict live-camera 30 FPS deadline compliance.

## Reproduce the audit

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.jetson.audit_lightweight \
  /home/megrad/VIDSTAB /home/megrad/video_stab \
  --output results/lightweight_audit
```

This only analyzes existing systems artifacts. It produces a source-hashed
inventory in `results/lightweight_audit/audit.json` and a comparison table in
`results/lightweight_audit/report.md`. Nine unique archives were found; three
copies in video_stab duplicate VIDSTAB results. The inventory hashes 1,819
source artifacts. No raw video or held-out quality data is read. Deduplication
uses relative paths and contents of CSV/JSON/TXT/LOG files, not directory names.

## Supported operating point

Primary archive: `system_20260831_135108`. Active-risk paired archive:
`system_risk_ablation_20260831_142949`.

| 720p workload | Mean FPS | Recorded p95 / p99 ms | Samples above 33.33 ms |
|---|---:|---:|---:|
| Regular, algorithm | 49.97 | 20.72 / 22.53 | 0 / 2,010 |
| Regular, software encoded | 32.85 | 31.61 / 33.50 | 21 / 2,010 (1.04%) |
| QuickRotation, risk on, algorithm | 49.63 | 20.72 / 22.59 | 0 / 1,825 |
| QuickRotation, risk on, software encoded | 30.71 | 34.40 / 36.24 | 181 / 1,825 (9.92%) |

These are descriptive pooled statistics including initialization. Current
file-mode instrumentation starts the timer after acquisition, includes the
writer call, and excludes read/decode. These exceedances are not capture
drops or measured live-camera deadline misses.

The main 30-minute encoded soak contains 145 complete repeated clip runs:
minimum/median/maximum 33.05/33.26/33.44 FPS, first/last ten-run means
33.273/33.263 FPS, maximum logged sensor temperature 53.97 C. No material
throughput decline is visible at this granularity. Processes restart between
clips; per-frame soak CSVs are unavailable. This does not establish continuous
process memory stability or per-frame soak deadlines.

Short runs report approximately 108 MB process RSS algorithm-only and 117 MB
encoded, with approximately 8 W total board power. RSS is not total board RAM.
Incremental power over idle is not an isolated measurement of algorithm power.
The configured 25 W power mode is distinct from measured consumption.

## Quality and scope

The historical MotionStab category table reports independent HF reductions of
57.36% Regular, 47.00% Crowd, 44.32% Parallax, 45.18% Zooming, and -2.47%
QuickRotation; overall 38.75% at 0.930 mean FOV. These are existing development
results, not a fresh test. Improving a Parallax category metric does not imply
that a global warp removes depth-dependent parallax.

Use the existing metric-selected qualitative successes and failures as
supplementary evidence. This audit did not perform a new human visual
assessment. Do not infer perceptual preference from path metrics alone.

## Remaining evidence

1. **External comparison:** these systems archives compare internal profiles
   and risk on/off. A same-board external causal baseline still needs matched
   clips, resolution, clocks, encoding, quality evaluation, memory, and power.
   Offline baselines must be labeled noncausal.
2. **Historical source:** the main run records commit
   `48880777cef0794036180718f813a0cdc2014e57`, `git_dirty=yes`, and config hash
   `c67bc6e67adec2e8710d656a9772e65cc1d2d1cedc7393abf92c1f076e4836d1`.
   No source snapshot or patch was found in these archives. Recover the exact
   source from the experiment machine if possible. Matching config or artifact
   hashes cannot recover missing code. A separate clock-proof file does record
   fixed CPU frequencies despite the automatic system.txt query's permission error.
3. **Live latency, if claimed:** measure an uninterrupted camera or paced-input
   run with acquisition-to-output timestamps, queue/drop counters, and thermal
   telemetry. The existing soak supports the narrower repeated-file claim.
4. **Perceptual support:** review synchronized raw/selected/external videos
   across the intended categories, including failures. A blinded preference
   study would strengthen this evidence.

These are future experiment requirements, not instructions to launch runs now.
Rejected coherence candidates remain rejected. No Jetson or held-out experiment
was launched. The manuscript source now states timing tails, soak behavior,
scope, and provenance limits. Historical generated tables were not recertified.
