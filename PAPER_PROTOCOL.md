# JetsonStab research protocol

JetsonStab is currently a tested reference implementation and experimental
platform. It is **not yet evidence for a publishable accuracy or Jetson-speed
claim**. This document separates what is implemented from what must still be
measured before submission.

## Research question

The defensible systems question is:

> Can confidence-gated global motion, correctly composed causal trajectories,
> and crop-feasible path planning provide a better stability/FOV/reliability
> trade-off under a fixed edge-device deadline?

Do not claim novelty from using phase correlation or classical causal
stabilization alone. Partial-block phase correlation has already been reported
at high speed on Jetson Nano in Cigla, CVPRW 2024:
<https://openaccess.thecvf.com/content/CVPR2024W/EVW/html/Cigla_Efficient_Video_Stabilization_via_Partial_Block_Phase_Correlation_on_Edge_CVPRW_2024_paper.html>.

## Implemented reference method

1. Resize only the motion-estimation image; retain full-resolution output.
2. Select spatially distributed Shi–Tomasi features.
3. Track with pyramidal LK and optional forward/backward consistency.
4. Fit a similarity transform with RANSAC.
5. Gate the estimate using track count, inlier count/ratio, spatial coverage,
   reprojection error, and physical transform limits.
6. Fall back to phase correlation when feature geometry is rejected.
7. Detect scene cuts and explicitly reset state.
8. Compose full 3×3 transforms; never add `(dx, dy, angle)` increments.
9. Filter the composed path with a timestamp-aware One Euro filter.
10. Compute the correction as `planned_path @ inverse(measured_path)`.
11. Constrain corrections to the configured crop budget and report the exact
    valid-pixel ratio.
12. Log capture drops, confidence, failures, zoom, timing, and latency.

The Python/OpenCV path is the portable reference. A publication-grade Jetson
backend should keep frames in NVMM/VPI and implement Harris/KLT and warp on
supported accelerators. NVIDIA VPI exposes the relevant primitives:

- Harris corners: <https://docs.nvidia.com/vpi/group__VPI__HarrisCorners.html>
- KLT tracker: <https://docs.nvidia.com/vpi/3.0/algo_klt_tracker.html>
- Perspective warp: <https://docs.nvidia.com/vpi/group__VPI__PerspectiveWarp.html>

Backend availability differs by Jetson SKU and VPI release; record it rather
than assuming PVA/CUDA support.

## Required datasets and splits

Use video-disjoint tuning, validation, and final-test manifests. Never tune on
the same five clips used for the final table.

- NUS stabilization categories, including Running.
- All available DeepStab paired sequences.
- Full MotionStab test split.
- A controlled synthetic set with exact Sim(2) camera paths.
- A released edge stress set: low texture, blur, low light, exposure changes,
  compression, moving foregrounds, parallax, fast rotation, rolling shutter,
  scene cuts, and frame drops.

Store manifests, source URLs, checksums, and licenses. Neighboring frames from
one source video must remain in the same split.

## Baselines

- Identity/raw input.
- The repository's legacy `jetson_stabilization.py`.
- TinyStab v3 or v6 with corrected inference geometry.
- OpenCV/FFmpeg two-pass stabilization.
- Partial-block phase correlation using the authors' stated settings.
- Representative mesh and learned methods when official code/checkpoints run.
- A noncausal offline method as a quality upper bound, clearly separated from
  real-time methods.

Report all failures and do not compare workstation runtime with Jetson runtime.

## Metrics

Treat each video, not each frame, as the statistical unit.

Quality:

- established stability, distortion, and cropping metrics from one pinned
  public evaluator;
- valid-pixel ratio, mean/max zoom, and zoom-velocity RMS;
- independently estimated high-frequency residual translation and rotation;
- low-frequency pan lag, overshoot, endpoint drift, and deliberate-pan gain;
- transform RMSE on controlled sequences;
- scene-cut and low-confidence recovery time;
- completion/failure rate.

Confidence:

- expected calibration error and Brier score against transform-error labels;
- risk/coverage curve as low-confidence frames are rejected.

Systems:

- capture-to-output p50/p95/p99 latency;
- sustained FPS, deadline misses, capture drops, and duplicates;
- CPU/GPU/RAM utilization, temperature, throttling, and power;
- incremental joules/output-frame over a capture-only baseline.

The trajectory reduction in `tools/summarize_metrics.py` is a regression
diagnostic derived from the method's own estimator. It must not be presented as
an independent headline quality metric.

## Independent rendered-output evaluation

The publication evaluator is separate from JetsonStab: it reopens encoded input
and output videos and fits full homographies with ORB+RANSAC. It implements the
commonly reported frequency-domain stability, FOV ratio, affine distortion, and
tile-correlation protocol, while recording registration coverage and an
independently estimated high-frequency reduction diagnostic. Crop ablations
must additionally report polygon-based valid-output and retained-source ratios;
the conventional scale-only FOV score does not penalize reflected or replicated
border content.

Run the complete resumable experiment:

```bash
bash scripts/run_paper_evaluation.sh
```

For a short pipeline check before the full run:

```bash
LIMIT=2 MAX_FRAMES=180 SPATIAL_STRIDE=5 \
  RESULT_DIR=results/paper_smoke \
  bash scripts/run_paper_evaluation.sh
```

The publication run must retain the defaults `LIMIT=0`, `MAX_FRAMES=0`, and
`SPATIAL_STRIDE=1`. `tools/compare_paper_results.py` joins methods by video,
computes video-level bootstrap intervals, paired sign-randomization tests,
paired Cohen's dz, Holm-adjusted p-values, and generates LaTeX/Markdown tables
plus a stability--FOV plot.

## Jetson measurement procedure

Test 480p, 720p, and 1080p at fixed camera settings. For each tested SKU:

1. Record module, JetPack/L4T, VPI, CUDA, OpenCV, GStreamer, camera, lens,
   encoder, fan mode, and ambient temperature.
2. Record the named `nvpmodel` mode; numeric IDs are platform-specific.
3. Separate stock-DVFS and locked-clock experiments.
4. Warm up, then run at least three repeated trials.
5. Include a 30-minute thermal-soak trial.
6. Capture `tegrastats` at a fixed interval, preferably 100 ms.
7. Report algorithm-only and full capture/encode latency separately.
8. Preserve raw per-frame CSVs and telemetry logs.

## Ablation sequence

1. Legacy additive trajectory.
2. Matrix composition.
3. Grid-balanced features.
4. Forward/backward and RANSAC confidence gates.
5. Phase fallback.
6. Confidence-responsive smoothing.
7. Crop-feasible correction constraint.
8. Estimator resolution and corner budget.
9. CPU versus VPI/CUDA/VIC deployment.

Plot quality versus crop, quality versus latency, and quality versus energy.
Report mean and median per-video results, paired bootstrap 95% confidence
intervals, an appropriate paired test, effect size, and multiple-comparison
correction.

## Reproducible commands

Run deterministic unit and synthetic regression tests:

```bash
python -m unittest discover -s tests -v
python -m tools.benchmark_synthetic --frames 240
python -m tools.benchmark_synthetic --frames 240 --moving-foreground --check
```

Collect the repeated Jetson hardware, power, thermal, and visual run from a
prerecorded file:

```bash
bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4
```

The timestamped result directory contains raw per-frame data, `tegrastats`,
resource measurements, per-repeat summaries, visual outputs, and aggregate
paper tables. For an individual raw run, regenerate its internal diagnostic
with:

```bash
python -m tools.summarize_metrics results/run.csv \
  --input-video /path/to/benchmark.mp4 \
  --output-json results/run-summary.json
```

Run independent output-based evaluation on a video-disjoint manifest:

```bash
MANIFEST=manifests/test.csv bash scripts/run_paper_evaluation.sh
```

The paper runner records method outputs, independent per-video results,
registration coverage, environment versions, hashes, and paired statistics.
