# Jetson setup

```bash
sudo apt-get install -y make python3-venv python3-numpy python3-yaml python3-opencv
make setup
python3 dataset.py
python3 benchmark.py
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
