# Jetson setup

```bash
sudo apt-get install -y make python3-venv python3-numpy python3-yaml python3-opencv
make setup
make benchmark
```

Use JetPack's system OpenCV. `make setup` creates a virtual environment with
system packages enabled, preserving the platform OpenCV when it is present.

The benchmark records, but does not change, `nvpmodel`, clock, L4T, thermal, and
power state. Choose fan, ambient, and power-mode conditions before starting.
The default run includes a 30-minute soak and writes one timestamped results
directory that should be copied back in full.

For a short end-to-end check after downloading MotionStab:

```bash
make benchmark-quick
```

After quality is frozen, run the supplemental prerecorded systems matrix:

```bash
make benchmark-system
```

This does not open a camera. It creates controlled 480p, 720p, and 1080p
variants of one real MotionStab clip, then measures the preferred Nano profile
with and without output encoding. It includes a one-minute idle-power baseline,
five repeats, portable peak-memory measurement, and a 30-minute 720p encoded
thermal soak. The scaled clips are systems workloads only and must not be used
as native-resolution quality evidence.

For a separately reported locked-clock condition, enable clocks before a second
run; the command records but never changes clock state itself:

```bash
sudo jetson_clocks
make benchmark-system
```
