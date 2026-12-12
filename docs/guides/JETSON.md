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
the frozen `configs/hardware/jetson_risk_aware.yaml` controller on prerecorded MotionStab
video, never a webcam, and records repeated 480p, 720p, and 1080p
algorithm/encoded paths plus a thermal soak.

Set the board's power and cooling state before measurement. The benchmark
records but does not change `nvpmodel`, clocks, L4T, temperatures, or power.
Submission runs require a captured fixed-clock report:

```bash
sudo jetson_clocks
sudo jetson_clocks --show | tee jetson-clocks-show.txt
make jetson
```

Keep stock-DVFS and locked-clock results separate and copy the complete result
directory back to the workstation.

After the main run, measure controller overhead on the identical QuickRotation
content and settings without repeating the thermal soak:

```bash
make jetson-risk-ablation
```

This prepares one 720p workload, records one idle baseline, and runs five paired
algorithm and software-encoded repetitions with risk disabled and enabled.
Profile order alternates across repetitions. It fails unless the disabled path
has zero activation and the enabled path activates.

## DeepStab location

`make dataset-deepstab` installs or validates the held-out corpus at
`datasets/DeepStab` inside the checkout. The loader also recognizes an official
copy at `~/Downloads/DeepStab`. Run `make evaluate` to print the exact detected
dataset root; DeepStab is used for file-based quality evaluation, not for the
Jetson systems or webcam benchmark.

## Live use

Set `capture.source` in the root `config.yaml` to `0`, a `/dev/video*` device,
or a stream URL, then run `python3 main.py`. The public API and this entry point
enable the lightweight foreground guard.
It uses balanced grid sampling, equal-weight tile motion, static corner anchors,
and whole-frame phase consensus to prevent a nearby hand or person from becoming
the camera-motion model. A rejected frame is treated like a tracking failure
(`foreground.rejection_mode: predict`): the path continues on a decaying
prediction and resets only after several rejections in a row. `reset` restores
the earlier behaviour, where every rejection restarted the path; `predict` cut
shock and raised HF reduction on 121 NUS clips not used for guard tuning (previously exposed in an
August mesh experiment). `foreground.guard_decisions:
false` skips rejections entirely; it lowered quality on NUS Crowd and Running,
so it is not the default.
See [the experiment index](../research/EXPERIMENT_INDEX.md). For supported USB webcams it also locks continuous
autofocus at the current position. The frozen paper engine and its recorded
results do not use this deployment-only guard. Any new paper run after the
methodology-file refactor must pass the repository's fresh implementation-hash
gate before it replaces the recorded revision.
