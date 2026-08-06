# JetsonStab video stabilization

JetsonStab is a causal, confidence-aware video stabilizer designed for reliable
real-time deployment on NVIDIA Jetson. The current paper pipeline uses spatially
distributed feature tracking, geometric quality gates, trajectory-aware
smoothing, and a bounded adaptive crop. It does not require a neural model at
runtime.

Start with prerecorded video. The offline command below never opens a webcam:

```bash
python -m tools.render_demo \
  --input /path/to/input.mp4 \
  --config configs/jetson_nano.yaml \
  --output-dir outputs/my-demo
```

It creates:

- `stabilized.mp4`: full-resolution stabilized video.
- `comparison.mp4`: compact input/stabilized view for inspection.
- `contact-sheet.jpg`: six representative side-by-side frames.
- `metrics.csv`: per-frame tracking, correction, crop, and timing data.
- `summary.json`: throughput, acceptance, zoom, validity, and output paths.

Use `--max-frames 300` for a quick check. The video exports do not copy source
audio.

## Install and verify

Python 3.10+ with NumPy, PyYAML, and OpenCV is sufficient:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tools.benchmark_synthetic --frames 240 --moving-foreground --check
```

The included profiles are:

- `configs/jetson_nano.yaml`: lowest-cost 480p Jetson profile and offline default.
- `configs/jetson_balanced.yaml`: default quality/speed tradeoff.
- `configs/jetson_orin_quality.yaml`: larger estimator and correction budget.
- `configs/jetson_csi.yaml`: live CSI capture through NVIDIA GStreamer.

The first three can all be applied to prerecorded videos with
`tools.render_demo`. Compare them on the same clip before choosing a deployment
profile.

## Paper evaluation

The completed evaluation and manuscript scaffold are documented in
[`paper/README.md`](paper/README.md), [`PAPER_PROTOCOL.md`](PAPER_PROTOCOL.md),
and [`BENCHMARKING.md`](BENCHMARKING.md). Compact CSV/JSON results are retained
under `results/`; rendered benchmark videos are reproducible intermediates and
are not required to build the paper.

On a Jetson, run the complete prerecorded-video hardware benchmark with:

```bash
bash scripts/run_jetson_paper_benchmark.sh /path/to/benchmark.mp4
```

This performs five repeated measurements per profile, records `tegrastats` and
process resource use, creates visual outputs, runs correctness checks, performs
a 30-minute thermal soak, and writes paper-ready CSV, JSON, and Markdown tables.

The legacy OpenCV implementation and TinyStab v6 checkpoint are retained only
as paper baselines. New deployment work should use `jetson_stabilizer`.

## Jetson deployment

Follow [`JETSON.md`](JETSON.md). The paper runner above uses only its video-file
argument and never opens a camera. Diagnose the Jetson installation with:

```bash
python -m jetson_stabilizer --diagnose
```

Live capture is intentionally a later deployment step. The production entry
point supports file, V4L2, USB GStreamer, and CSI GStreamer sources, while the
offline renderer above accepts regular files only.

## Repository layout

```text
jetson_stabilizer/   production causal stabilizer
configs/             Nano, balanced, Orin, and CSI profiles
tools/               offline rendering and evaluation tools
scripts/             reproducible benchmark runners
tests/               geometry, tracking, smoothing, crop, and capture tests
paper/               manuscript, tables, figures, and artifact notes
results/             ignored benchmark artifacts and compact measurements
opencv_methods/      retained legacy paper baseline
TinyStab/            retained neural paper baseline
```

The global similarity model is fast and robust on edge hardware. Strong
parallax, rolling shutter, and large independently moving foregrounds remain
explicit limitations; see the paper protocol for evaluation and proposed
extensions.
