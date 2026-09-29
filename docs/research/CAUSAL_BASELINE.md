# Selected external causal baseline: FFmpeg deshake

Status: the matched Jetson run is complete. The two development clips compare
JetsonStab, FFmpeg deshake, and identity under a shared output pipeline. The
source-frozen results are shown in [RESULTS.md](RESULTS.md). Keep this causal
comparison separate from the older two-pass libvidstab quality baseline.

FFmpeg's CPU `deshake` is a practical classical causal reference for the
lightweight stabilization claim. The official implementation estimates motion
between the incoming frame and its saved reference, stores the incoming frame
as the next reference, and emits the current output. It does not require a
future-frame window or an offline detection pass. This is an inference from
its `filter_frame` implementation, not a claim that every enclosing FFmpeg
pipeline is free of buffering.

Sources:
- https://ffmpeg.org/ffmpeg-filters.html#deshake
- https://www.ffmpeg.org/doxygen/8.0/vf__deshake_8c_source.html

The documentation targets small horizontal/vertical camera shake. This is a
credible external classical baseline, not a modern state-of-the-art quality
competitor. Keep NNDVS and offline libvidstab as separately scoped context.

## Freeze before evaluation

Use defaults explicitly, with no tuning on the two clips:

`deshake=rx=16:ry=16:edge=mirror:blocksize=8:contrast=125:search=exhaustive`

Record the exact Jetson FFmpeg version, build configuration, executable hash,
and corresponding source version before running. Verify causality against
that release too; the inspected 8.0 source is rationale, not a version pin for
the Jetson's older binary. Capture `ffmpeg -h filter=deshake` and fail if options
are unsupported. Mirrored borders are synthesized content, not source-valid
coverage; inspect them and report border policy beside quality scores.

## Matched protocol used for the completed run

1. Reuse the exact hashed Regular and QuickRotation 720p workloads from the
   completed bundle. Freeze the selected configuration and source again. Keep
   coherence, learned tracking and foreground guard off. Do not change deployed
   defaults or touch held-out data.
2. Measure selected, deshake, and an identity conversion/encoding control in
   the same session. Use five paired repetitions with recorded alternating
   method order, a declared warmup, the same board/power mode, fixed clocks,
   cooling, CPU thread budget, and telemetry interval.
3. Use one common decode/color-conversion/encode harness. For the encoded
   comparison, route both outputs through the same FFmpeg binary and explicit
   MPEG4 q=3, yuv420p, no B-frames, two encoder threads; include the same stages
   in the reported wall clock. Retain actual frame count, resolution and FPS.
   Include pipe and conversion costs in whole-system timing, rather than
   silently subtracting them or calling it pure algorithm time.
4. Report a separate no-encoding path using the same input/output transport,
   discarding frames only after all method output has been received. Collect
   per-frame completion timestamps with a defined boundary; do not infer
   deadline misses from FPS or copy the existing OpenCV timer into the FFmpeg
   column. Until a common per-frame boundary is instrumented, report only
   whole-run throughput for that comparison.
5. Sample total board power and temperature over the same measurement window,
   record idle separately, and account for memory of all concurrently active
   processes. A single child's peak RSS is not a pipeline-wide peak. Preserve
   raw timing, power, frame counts, commands, source, versions and hashes.
6. Independently score the first encoded repetition per clip for all methods,
   retaining all performance repetitions. Present HF reduction, distortion,
   FOV, registration coverage, and synchronized output videos. Inspect mirrored
   borders and intentional-pan lag; do not equate scale-based FOV with coverage.

Two clips only support a systems case study. A broader external quality claim
would require development-only category coverage with parameters held fixed.
Do not benchmark deshake alone and compare its FPS to the old OpenCV-encoded
run: that would repeat the encoder/timing mismatch in the offline reference.

No rerun of the completed 30-minute soak is needed merely to select this baseline.
See the implemented runner and measurement-boundary details below.

## Implemented matched runner

`jetson_stabilizer.benchmarking.jetson.causal_compare` implements a common OpenCV
file decoder and BGR raw-frame pipe into FFmpeg for all three methods. Selected
runs the frozen engine before the pipe; deshake runs its filter inside FFmpeg;
identity provides the conversion/output control. All encoded outputs use the
same yuv420p conversion, MPEG4 q=3, no B-frames, and two encoder threads.
The no-encode path still drains the filtered output through the null muxer.

Reports use whole-worker wall time including initialization, decoding, transport,
processing and output drain. There are no per-frame completion or deadline
claims for the buffered-pipe comparison. Process-tree RSS is sampled every
20 ms, sums shared pages more than once, and may miss transient peaks. This is
not directly comparable to historical single-process peak RSS. Method order
rotates and reverses across the five repeats. No additional soak is scheduled.

The runner records failed exceptions instead of leaving an ordinary failure
marked running. A power loss or forced kill can still prevent finalization;
completion must be verified before analysis. Completed old results are untouched.
