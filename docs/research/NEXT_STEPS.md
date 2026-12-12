# Current research cycle — 2026-11-04

For the follow-up experiments and live-camera status, see the
[November 30 evaluation](ROADMAP_RUN.md).

Update, 2026-11-11: use the [automatic known-motion suite](../guides/OBJECTIVE_VALIDATION.md)
to make engineering decisions without playback preference. The earlier
playback tasks below remain supplementary; they are not an approval gate for
objective tests. The synthetic suite evaluates rendered pixels and both
foreground-guard modes. Human-preference claims still need perceptual evidence.
The declared protocol is [objective_validation.yaml](../../configs/experiments/objective_validation.yaml).
The [new source snapshot](../../results/objective_validation_20261111/reference_v4/freeze.json)
retains the observer and renderer used for this cycle. Earlier incomplete
observer-calibration runs are explicitly invalidated or superseded.
The [completed results](OBJECTIVE_RESULTS.md) contain 26 passes and six
held-out correspondence flags across 32 runs, with no invalid measurements.
The next automated task is to distinguish descriptor mismatches from actual
deformation before changing the stabilizer in response to those flags.

Start with the [experiment index](EXPERIMENT_INDEX.md) and
[five-paper review](LITERATURE_REVIEW.md). The historical manuscript evidence
and the current guard-enabled implementation are different operating points.
The files below preserve that distinction.

| Work item | Status / evidence |
|---|---|
| Freeze current implementation | [Reference snapshot](../../results/research_cycle_20261104/reference/freeze.json): complete source copies, effective inherited configuration, dirty-tree patch, environment and evaluator hashes. Guard enabled, minimum zoom 1.08, Kalman disabled. |
| Index existing experiments | [Tracked registry](experiment_registry.json), generated [index](EXPERIMENT_INDEX.md), and [metadata inventory](../../results/research_cycle_20261104/inventory.json). Existing experiment directories remain at their recorded paths. |
| Resolve metric/visual disagreement | [Synchronized review page](../../results/research_cycle_20261104/zoom_review/index.html), [clip 27](../../results/research_cycle_20261104/zoom_review/27.mp4), [clip 28](../../results/research_cycle_20261104/zoom_review/28.mp4), [observations sheet](../../results/research_cycle_20261104/zoom_review/OBSERVATIONS.md). Human playback observations are pending; no preference is inferred from metrics. |
| One focused algorithm experiment | **Rejected.** [Declared protocol](../../configs/experiments/research_pilot.yaml), [pilot report](../../results/research_cycle_20261104/kalman_pilot/report.md), [decision](../../results/research_cycle_20261104/kalman_pilot/decision.json). Only the existing Kalman enable flag changes; crop/guard stay fixed. |
| Continuous live validation | Harness implemented; [desktop smoke](../../results/research_cycle_20261104/live_smoke/summary.json) completed. This host is x86_64 with no camera or tegrastats; live Jetson measurement requires that hardware. |
| Literature | LSstab added to the manuscript and bibliography; [comparison of five papers](LITERATURE_REVIEW.md) identifies actual versus unmeasured baselines. |

## Reproduce the new reference and pilot

Run from the repository checkout using its configured environment. Output
directories are create-only: choose a new destination for another experiment.
Snapshots include uncommitted source and never depend on a clean Git commit.

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.research_cycle verify \
  --snapshot results/research_cycle_20261104/reference

# New cycle only; use a new destination rather than replacing the reference.
.venv/bin/python -m jetson_stabilizer.benchmarking.research_cycle freeze \
  --config config.yaml --output results/new-cycle/reference
.venv/bin/python -m jetson_stabilizer.benchmarking.research_cycle pilot \
  --snapshot results/new-cycle/reference \
  --protocol configs/experiments/research_pilot.yaml --output results/new-cycle/kalman_pilot
```

The pilot reexecutes Python in the verified snapshot, records exact input
hashes and both effective configurations, and reads only the five declared
MotionStab development inputs. It does not read paired stable references,
NUS or DeepStab. Each arm starts a fresh stabilizer, uses the complete video,
the same encoding and evaluator, and an explicitly seeded OpenCV RNG.
The snapshot is verified again when the pilot starts. Successful runs retain
output hashes. Ordinary exceptions record a failed request rather than an
apparently running experiment; interrupted runs should still be checked.

The thresholds are engineering screening choices fixed before execution, not
published standards or a significance test. Passing a five-clip screen would
only justify broader development validation. A failed screen rejects that
candidate configuration without searching parameters on these clips. A new
research hypothesis needs a separate declared experiment.

The completed pilot improves QuickRotation/27 and /28 by 4.492 and 4.387 HF
points, but Regular/0, Crowd/0 and Zooming/0 lose 68.932, 69.271 and 43.248
points. Control non-inferiority, per-clip non-inferiority and distortion checks
fail. The current parameterization is rejected; no deployment profile is
changed. This does not establish that every Kalman formulation would fail.

The next useful algorithm diagnosis is the rendered defect observed during
playback and its relation to estimator rejection/crop events. Merely replacing
the causal smoother has now failed this declared check. Complete that diagnosis
before selecting another candidate or modifying these screening thresholds.

## Review the zoom disagreement

The 1.04 crop already has a full-corpus comparison. In the saved guard-enabled
study, MotionStab HF reduction falls from 34.505% to 18.016%, although
QuickRotation improves from -5.664% to -1.921%. Those values differ from the
paper's 38.753% because the studies do not share the same engine/evaluator
provenance. Do not replace paper table values with these observations.

On clips 27 and 28, both the original HF metric and the source-scale/acceleration
diagnostics favor lower zoom. The root configuration records an earlier visual
preference for 1.08. Record the timestamp and visible defect that explains the
preference before proposing another objective. Panel-resized playback supports
temporal review; use original outputs for pixel-level detail. An agent-generated
review page is not a completed human review.

## Run on the Jetson

Transfer the entire `reference/` directory so source and hashes travel together.
Use the Jetson Python environment with OpenCV and NumPy. From the copied
snapshot's `source/` directory:

```bash
python -m jetson_stabilizer.benchmarking.jetson.continuous_run \
  --snapshot .. --output ../../live-preflight --preflight

python -m jetson_stabilizer.benchmarking.jetson.continuous_run \
  --snapshot .. --source 0 --warmup-seconds 30 --seconds 600 \
  --output ../../live-camera-algorithm

# Separate trial through the configured writer; no pipeline restart during a trial.
python -m jetson_stabilizer.benchmarking.jetson.continuous_run \
  --snapshot .. --source 0 --warmup-seconds 30 --seconds 600 --encode \
  --output ../../live-camera-encoded
```

Keep device power mode, clocks, cooling, input resolution/rate and camera
motion protocol recorded and fixed. The CLI logs negotiated resolution/rate
and writer backend in `run.log`. The harness saves the full frame CSV, sampled
process RSS, raw tegrastats, software delivery latency percentiles, observed
capture-thread skips and state resets. It excludes warmup and post-window frames
from latency summaries, requires a full observation window and power samples,
and marks early exits incomplete. Total board power is not isolated algorithm
power; idle subtraction and incremental joules require a matched idle trace.

The timestamp boundary starts **after `VideoCapture.read()` returns**. It
includes application queue age and the writer call, but excludes exposure,
driver buffering, asynchronous encoder completion and display. Therefore its
33.33 ms exceedances at 30 FPS are software delivery budget exceedances, not
sensor-to-output deadline measurements. Capture-thread skips cannot reveal
all upstream sensor/driver drops. True sensor latency needs timestamp-capable
capture or an optical timing setup on the actual camera.

For a desktop harness check only:

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.jetson.continuous_run \
  --snapshot results/research_cycle_20261104/reference \
  --smoke-file /path/to/development-video.mp4 --smoke-frames 45 --encode \
  --output results/new-desktop-smoke
```

This is unpaced file processing and cannot establish live performance. Live
mode refuses non-Jetson hosts and ordinary file inputs.

## Next decision after this cycle

Use the automatic known-motion checks to diagnose the next engineering failure.
Playback observations can supplement that diagnosis. If the declared candidate fails,
retain the reference and document the failure; do not promote it on the basis
of QuickRotation alone. If a later candidate passes a new development screen,
validate all MotionStab categories and run the continuous Jetson trials before
evaluating one genuinely fresh corpus. NUS and repeatedly inspected DeepStab
are exposed data for subsequent development.

The existing matched deshake runner remains a two-clip systems case study.
Expansion requires a declared multi-category manifest and the same frozen
source, encoding, hardware and timing boundaries for every method. That broader
hardware comparison is pending; the desktop pilot does not replace it.

Regenerate the index from existing local evidence:

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.research_cycle index \
  --inventory results/research_cycle_20261104/inventory.json
```

The generated Markdown is tracked; large results/snapshots remain ignored.
The index command requires its linked local evidence and never downloads or
recreates missing experiments.
