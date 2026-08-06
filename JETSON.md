# Jetson prerecorded-video paper run

The paper benchmark uses a regular video file only. It never opens a webcam,
V4L2 device, or CSI camera.

## One-time setup

Use JetPack's system OpenCV so platform GStreamer support remains available:

```bash
sudo apt-get install -y python3-venv python3-numpy python3-yaml python3-opencv
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m jetson_stabilizer --diagnose
```

Do not install `opencv-python` into this environment unless intentionally
replacing JetPack's OpenCV.

Copy one prerecorded benchmark video onto the Jetson, then run from the
repository root:

```bash
bash scripts/run_jetson_paper_benchmark.sh /absolute/path/to/benchmark.mp4
```

Leave the terminal open. The default includes a 30-minute thermal soak. Results
go to `results/jetson_paper_YYYYMMDD_HHMMSS/`; copy that complete directory back
to the desktop when the script prints `status=complete`.

The script records the current `nvpmodel` and clock state but does not change
them, require root, lock clocks, or control the fan. Choose those experimental
conditions before starting and report them with ambient temperature and module
model. Run stock and locked-clock conditions in separate result directories if
both are part of the paper.

For an initial check without the thermal soak:

```bash
REPEATS=1 MAX_FRAMES=300 SYNTHETIC_FRAMES=240 SOAK_MINUTES=0 \
  bash scripts/run_jetson_paper_benchmark.sh /absolute/path/to/benchmark.mp4
```

For the publication run, retain the defaults or explicitly record overrides:

```bash
REPEATS=5 MAX_FRAMES=1800 SOAK_MINUTES=30 SOAK_PROFILE=nano \
  bash scripts/run_jetson_paper_benchmark.sh /absolute/path/to/benchmark.mp4
```

The final paper table is `paper-summary.md`; raw repeats are in
`paper-runs.csv`. Blank power columns mean the module's `tegrastats` output did
not expose a supported total input-power rail.
