# Jetson setup

Install JetPack's OpenCV and create the environment:

```bash
sudo apt-get install -y make python3-venv python3-numpy python3-yaml python3-opencv
make setup
```

The research order is deliberate. Develop and obtain a held-out quality pass
on a desktop first. Then copy the frozen repository and datasets to the Jetson
and run:

```bash
make jetson
```

The command refuses to run without a matching held-out pass. It uses
the frozen `configs/jetson_risk_aware.yaml` controller on prerecorded MotionStab
video, never a webcam, and records repeated 480p, 720p, and 1080p
algorithm/encoded paths plus a thermal soak.

Set the board's power and cooling state before measurement. The benchmark
records but does not change `nvpmodel`, clocks, L4T, temperatures, or power. For
a separately reported locked-clock condition:

```bash
sudo jetson_clocks
make jetson
```

Keep stock-DVFS and locked-clock results separate and copy the complete result
directory back to the workstation.
