# Benchmark protocol

The sequence is enforced in code:

1. Develop only on deterministic synthetic stress tests and MotionStab.
2. Require non-regression on all 44 MotionStab QuickRotation videos.
3. Freeze the candidate configuration hash.
4. Evaluate once on the untouched DeepStab corpus.
5. Run the frozen candidate on all 220 MotionStab videos and report categories.
6. Render metric-selected qualitative successes and failures.
7. Run fixed-clock Jetson systems and paired same-clip risk overhead.
8. Stage hash-validated assets and compile the manuscript.

NUS has already influenced an earlier rejected experiment and is spent test
data. It is excluded from the active pipeline.

## Commands

```bash
make benchmark
make evaluate           # confirms that the frozen gate passed
make dataset-deepstab   # only after the command above requests it
make evaluate
make final-quality
make qualitative
make jetson
make jetson-risk-ablation
make paper
```

These commands run in the foreground and print progress as it happens. Runs are
checkpointed below `results/study/`; rerunning a stage resumes completed video
metrics. A changed candidate configuration invalidates the held-out gate.

## Development gate

`make benchmark` is a controlled intent-controller ablation. Both `legacy` and
`coherent` load `configs/jetson_risk_aware.yaml`, including the same motion,
crop, risk, and rendering settings. The runner changes only
`smoothing.intent_coherence_enabled`, records both typed overrides in the
render metadata, and records the invariant in `decision.json`. Synthetic tests
cover blur, parallax, rolling shutter, feature loss, crop saturation, and their
combined case. The real-video unit is one complete video, not one frame.

Promotion requires all 44 QuickRotation videos, at least a 1.0-point gain in
independently estimated HF reduction, and LF-path non-inferiority within 0.002.
Mean FOV may fall by at most 0.002, minimum-distortion score by 0.002, and tile
correlation by 0.001. Every synthetic stress must retain full coverage and may
lose at most 0.1 shake-reduction points. Failure writes
`results/study/development/decision.json` and locks later stages.

## Held-out evaluation

DeepStab is downloaded from the authors' official release and validated for 60
synchronized unstable/stable pairs. It is not inspected or used for parameter
selection before the development gate passes.

The held-out table contains raw input, the frozen candidate, paired stable
recording, and FFmpeg's external two-pass libvidstab implementation. Every
output is reopened and scored by the same ORB+RANSAC evaluator. The video-level
comparison includes bootstrap confidence intervals, paired sign-randomization
tests, paired Cohen's dz, and Holm correction.

The stable recording is a paired reference, not pixel-aligned ground truth.
Libvidstab is noncausal and is reported as an offline quality baseline, not as a
real-time competitor.

## Metrics

Report LF path ratio, independent HF reduction, FOV, affine distortion, tile
correlation, registration coverage, completion rate, and the per-video raw
table. Hardware results separately report p50/p95/p99 latency, sustained FPS,
drops, memory, temperature, power, and thermal-soak behavior.

Deployment telemetry also separates grid-distributed Shi--Tomasi detection
(`feature_detection_ms`), LK tracking, global-model fitting, optional XFeat
extraction and matching, phase fallback, the complete motion/path stage, and
the full-resolution warp. Hybrid logs additionally record whether learned
matches entered the shared fit. This makes each front-end cost and fusion
decision measurable rather than inferred from the broader motion-stage time.

Do not mix values copied from papers with this table. External methods must
produce videos for the identical manifest and pass through this evaluator.
