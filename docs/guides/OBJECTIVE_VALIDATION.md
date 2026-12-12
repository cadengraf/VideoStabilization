# Automatic validation against known motion

Use generated scenes with a known intended camera path to make development
decisions without playback preference. The suite is independent of the
stabilizer's reported trajectory and correction matrices. It reads the actual
output pixels and records explicit pass, fail, or invalid-measurement outcomes.

The [2026-11-11 results](../research/OBJECTIVE_RESULTS.md) used the ORB
correspondence residual as a gate. The current protocol uses tracked landmarks
and keeps the ORB residual in the saved diagnostics.

## Run

From the checkout with its environment ready:

```bash
make objective-evaluate OBJECTIVE_OUTPUT=results/my-objective-run
# Same evaluation, but return a failing exit code if any criterion fails:
make objective-check OBJECTIVE_OUTPUT=results/my-next-objective-run
```

For a reproducible source snapshot, first freeze a new reference:

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.research_cycle freeze \
  --config config.yaml --output results/new-objective/reference
.venv/bin/python -m jetson_stabilizer.benchmarking.benchmark_objective \
  --snapshot results/new-objective/reference \
  --protocol configs/experiments/objective_landmarks.yaml \
  --output results/new-objective/evaluation --check
```

Outputs are create-only. A run saves protocol bytes and source hashes before
processing, the full effective configuration, environment, per-frame evidence,
input/output frame-stream hashes, results, declared decisions and a Markdown
report. Ordinary exceptions mark the request failed. A nonzero `--check`
result can mean a completed evaluation found a failure; inspect `decision.json`
and `request.json` to distinguish that from an execution error.

`--case already_steady`, for example, runs only that named case, with a partial
suite label. Partial execution cannot establish a full-suite pass.

## Stimuli and guard modes

The default protocol fixes 640×360, 30 FPS, 240 frames, two random seeds and both
foreground-guard modes: 32 runs total. Inputs are generated independently of the
stabilizer's decisions and hashed to verify that guard-on and guard-off receive
identical frames. No public dataset or paired stable video is opened.

| Case | Defined intended movement | Added disturbance |
|---|---|---|
| Stationary shake | Stationary scene | Known translation and rotation jitter |
| Pan shake | Constant pan | Known jitter |
| Deliberate turn | Two 15-degree/s turns, with stationary intervals | Known jitter |
| Moving foreground | Constant pan | Jitter and a separately moving textured foreground patch |
| Motion blur | Constant pan | Jitter and varying horizontal blur |
| Feature blackout | Constant pan | Jitter plus 15 completely textureless frames |
| Already steady | Stationary scene | None; detects introduced motion and reports fixed crop cost |
| Scene cut | Stationary scene | Jitter and a change to a different scene halfway through |

`configs/experiments/objective_fast_pan.yaml` adds `pan_burst` cases with the same limits.
Each case rests, pans with a trapezoidal velocity profile, rests and pans back.
`regular_pan` and `fast_pan` use speeds and accelerations measured from the
MotionStab Regular and QuickRotation inputs; the protocol header records them.
`configs/experiments/objective_fast_pan_blur.yaml` adds a `pan-blur` effect: a horizontal
blur of `shutter_fraction` × the intended pixels moved in that frame, applied
equally to the reference image.
`configs/experiments/objective_fast_pan_parallax.yaml` adds a `parallax` effect: the bottom
`near_fraction` of the frame is a near layer that pans `parallax_factor` times
as far as the background. The background defines the intended path and the
near band is excluded from scoring.
Every per-frame record also saves stabilizer telemetry (resets, rejected
motion, crop fraction, risk retention) for labelling only. `--override` runs a
recorded diagnostic setting on the same generated inputs, and
`python -m jetson_stabilizer.benchmarking.fast_pan_attribution` compares such
arms by motion phase and event.

The scene is drawn on an oversized canvas so the input view does not synthesize
reflected camera borders. Geometry is constructed with a separate OpenCV affine
construction, rather than the stabilizer's pose conversion helpers.
Distinct coarse corners are distributed across the canvas to make the planar
fixtures measurable. These textures are calibration scenes, not a claim of
natural-video diversity. In the blur case the reference receives the same
blur kernel so existing acquisition blur is not called rendering damage.

## Independent rendered measurement

For each frame, a clean reference image shows the defined intended view. ORB
descriptors register that reference separately to input and output and supply
the initial alignment for the landmark check. Known probe locations are
projected into the input using the injected fixture motion. Forward-backward
tracking measures their output locations in background patches. A similarity
fit uses one interleaved subset. The remaining probes measure deviations from
the fit, and a separate support gate requires enough trackable landmarks.

A single constant similarity framing per scene is removed so a fixed crop does
not count as camera jitter. The observer never realigns each frame's motion
away when scoring the path. It also never removes an arbitrary initial
homography: doing so could hide a permanently sheared renderer.

| Measurement | Definition and purpose |
|---|---|
| Rendered residual acceleration reduction | Second differences of observed output pose minus known intended pose, compared with the same quantity from observed input. Rotation is converted to equivalent edge-pixel displacement. Tests fast unwanted motion; separate from real-video HF reduction. |
| Target error | RMS displacement of an interior grid between the framing-adjusted output and the intended view; report its frame p95. Prevents smooth but incorrect motion from passing. |
| Pan/turn gain and angular error | Actual intended-motion components relative to the defined path. A frozen output cannot pass an intended pan. Angular error reports p95 lag/overshoot magnitude. |
| Introduced motion | For an already steady input, RMS pose variation after constant framing removal. No shake percentage is reported when no shake was planted. |
| Landmark residual and affine anisotropy | Measure deviations from a fitted global similarity and unequal scaling. The former ORB held-out residual is retained for comparison. |
| Aligned PSNR | Pixel error against the geometrically aligned target over common, eroded background support. Foreground pixels and unsupported borders are excluded. Exact matches cap at 100 dB; an empty mask produces no score, never a perfect score. |
| Coverage/content/support | Independently estimated source-backed output coverage, retained source area, comparison-mask area and spatial match support. Prevents a tiny successful region or extra crop from hiding damage. |
| Registration and observer calibration | Counts missing registrations. Checks the input observer against known injected translation before interpreting output quality. Invalid input measurement is explicitly inconclusive. A black output does not invalidate a correctly measured input; it fails output checks. |
| Recovery | First of three consecutive observable, registered output frames within the target-error bound after features return or a scene changes. Reports delay in frames and fails if recovery is absent/too late. |

Every eleventh frame, plus scene starts and blackout recovery boundaries,
also receives a separate **known-correct rendering control**. The sampling
stride covers every phase of the four-frame blur cycle. For this control,
the exact injected camera transform is inverted, the intended transform is
applied, and the same fixed crop is rendered from the actual input. This control
includes the input's interpolation, blur, foreground and border support; it
does not hallucinate a clean image from a damaged input. It never supplies
information to the stabilizer or the main output observer. If the observer
cannot measure this correct control within the image/geometry/support limits,
the case is marked `measurement_invalid`, rather than blaming the method.

Source coverage uses double-precision polygon clipping. Tests include nearly
coincident identity rectangles, for which floating-point polygon intersection
can otherwise give an incorrect overlap.

The blackout enters the stabilizer but cannot support image registration.
Its known unobservable frames are counted and explicitly excluded from image
accuracy denominators. Acceleration uses only contiguous, observable,
successfully registered triples within a scene; it never interpolates through
blackouts or differentiates across cuts. Registration coverage is required so
difficult output frames cannot disappear silently from averages.

## Decisions and limits

Thresholds in `configs/experiments/objective_landmarks.yaml` are declared engineering
criteria, not published standards. They cover output registration, shake,
intended motion, image fidelity, content and recovery. They remain unchanged
after seeing results. Every seed and guard mode receives its own checks; an
overall average cannot override a failed case.

Use `--protocol configs/experiments/objective_validation.yaml` to replay the original
ORB-based decision rule. Both protocols use the same stimuli and share the
other engineering limits.

The new observer has positive/negative controls: constant crop, known pixel
translation, black output, a frozen frame during a pan, global shear, an empty
comparison mask and interrupted recovery. These tests validate what the
evaluator detects before it is used to judge the method.
Additional full-contract controls require an analytically corrected render to
pass and untreated shake to fail. The initial incomplete evaluator runs on
2026-11-11 are retained with explicit invalidation records; they are not method
evidence. No deployment setting or acceptance limit was changed during observer
calibration.

The observer checks the pre-encoding rendered frames. Encoder behavior remains
part of the separate encoded-output and live-system evaluations.
These are planar synthetic scenes. They do not establish perceptual preference,
depth-dependent parallax correction, rolling-shutter correction, real-scene
generalization or Jetson deadlines. Retain independent real-video evaluation
and hardware timing alongside them. Visual preference is supplementary to
engineering correctness and is only required for claims about human preference.

The older `benchmark_synthetic` remains available. It now accepts
`--foreground-guard` / `--no-foreground-guard` explicitly; its default remains
guard-off for historical regression compatibility. Its internal correction
diagnostic and this pixel-based suite must keep separate result names.
