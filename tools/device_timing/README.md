# Device timing

Measures per-frame compute of the `jetson`, `zero_delay_wide` and `pi_zero`
profiles on a Jetson or Raspberry Pi. Decode is excluded. Each configuration
runs on all cores and on one core, three repeats.

From the desktop checkout (replace the address, or set `DEVICE` once at the
top of the Makefile):

```bash
make transfer DEVICE=jetson@<jetson-ip>     # pack + copy + unpack to ~/device_timing
make device-run DEVICE=jetson@<jetson-ip>   # run there, copy results back
```

For a Pi, use `DEVICE=pi@<pi-ip>`. `transfer` packs the stabilizer and two test
clips (17 MB) and unpacks them on the device. The clips are read from the folder in
`CLIPS` (default `~/VIDSTAB/jetson_legacy_bundle_v2/measurements/QuickRotation/workloads`).
That folder must contain `480p.mp4` and `720p.mp4`; set `CLIPS=/your/folder` to use other clips. `device-run` runs `run.sh` there
and copies the results back to
`results/device_timing/<host>_<time>/`. `summary.md` holds the table.
`host.txt` records the power mode and clocks.

If the device is missing Python packages, `run.sh` prints the `apt` command to
install them. Install them, then run `make device-run` again; no new transfer is needed.

Manual route (USB stick, no SSH): run `tools/device_timing/device_timing.sh pack`, then copy
`results/device_timing/device_timing.tar.gz` to the device. There, run
`tar xzf device_timing.tar.gz && cd device_timing && ./run.sh`.
The results are written to `device_timing/out/`.

The device needs Python 3 with OpenCV, NumPy and PyYAML. JetPack includes
OpenCV. Pi Zero 2 W (512 MB) is detected automatically: it runs 480p and 360p
with 120 frames instead of 480p and 720p.
