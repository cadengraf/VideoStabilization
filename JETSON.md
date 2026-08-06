# Jetson deployment

## Supported reference path

The Python/OpenCV implementation is intended to be a dependable reference on
Jetson Nano and Orin-class modules. Motion estimation operates on a small
grayscale frame; only the final warp touches full resolution. It has no PyTorch
or checkpoint dependency.

It does not yet keep the complete path in NVMM or VPI. Therefore, paper claims
must describe it as the OpenCV CPU reference unless a separate accelerated
backend is implemented and measured.

## Environment

Start with the OpenCV supplied by JetPack because it may include the platform's
GStreamer integration. A virtual environment should retain system packages:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install PyYAML numpy
python -m jetson_stabilizer --diagnose
```

Avoid installing `opencv-python` into that environment unless you deliberately
want the PyPI CPU build. PyPI wheels normally replace the system `cv2` and omit
Jetson's GStreamer integration.

The diagnostic should report the actual OpenCV version, GStreamer support,
CUDA-visible OpenCV devices, architecture, and Jetson release. CUDA device
count zero does not prevent the CPU reference from running.

## USB camera

List formats supported by the camera:

```bash
v4l2-ctl --list-devices
v4l2-ctl --device=/dev/video0 --list-formats-ext
```

Start with:

```bash
python -m jetson_stabilizer \
  --config configs/jetson_balanced.yaml \
  --source /dev/video0 --backend v4l2
```

If output is exactly 15 FPS while motion plus warp takes much less than 66 ms,
the camera—not the stabilizer—is limiting the rate. Confirm its active mode:

```bash
v4l2-ctl --device=/dev/video0 --get-fmt-video
v4l2-ctl --device=/dev/video0 --get-parm
v4l2-ctl --device=/dev/video0 --list-formats-ext
```

Request a common 30 FPS webcam mode explicitly:

```bash
v4l2-ctl --device=/dev/video0 \
  --set-fmt-video=width=640,height=480,pixelformat=MJPG \
  --set-parm=30

python -m jetson_stabilizer --config configs/jetson_balanced.yaml \
  --source /dev/video0 --backend v4l2 \
  --width 640 --height 480 --fps 30 --fourcc MJPG
```

Some webcams reduce their frame rate in low light by extending exposure. Check
`v4l2-ctl --device=/dev/video0 --list-ctrls` for an exposure-priority or
low-light control; names and valid values are camera-specific.

The balanced and Nano profiles use a fixed 1.06× crop to avoid zoom pumping.
For less crop, pass `--no-adaptive-crop --zoom 1.04`. A smaller crop necessarily
reduces the maximum correction before borders would become invalid.

If the camera supports MJPEG and JetPack OpenCV has GStreamer, select
`gst-usb-mjpeg` in a copied config. The appsink uses a one-frame queue and drops
stale frames to keep latency bounded.

## CSI camera

```bash
python -m jetson_stabilizer --config configs/jetson_csi.yaml
```

`configs/jetson_csi.yaml` uses `nvarguscamerasrc`, NVMM capture, and
`nvv4l2decoder`/`nvvidconv` where applicable. The current Python reference still
converts the appsink output to CPU BGR for OpenCV processing.

## Output encoding

When GStreamer is available, `runtime.output_backend: auto` first tries
`nvv4l2h264enc` and falls back to OpenCV `mp4v`. Set:

```yaml
runtime:
  output_backend: gstreamer
  output_bitrate: 8000000
```

to require the NVIDIA H.264 encoder and fail rather than silently falling back.

## Performance profiles

- Nano/low power: `configs/jetson_nano.yaml`
- Orin balanced: `configs/jetson_balanced.yaml`
- Orin quality: `configs/jetson_orin_quality.yaml`
- CSI capture: `configs/jetson_csi.yaml`

For maximum throughput, disable preview and output independently:

```bash
python -m jetson_stabilizer \
  --config configs/jetson_nano.yaml \
  --no-preview --max-frames 1000 \
  --metrics results/nano-headless.csv
```

Replay the same file for fair configuration comparisons:

```bash
python -m jetson_stabilizer \
  --config configs/jetson_nano.yaml \
  --source test.mp4 --backend file --no-preview \
  --metrics results/nano-file.csv
```

Do not infer end-to-end live latency from file throughput. Live runs report
timestamps, capture drops, and p50/p95/p99 capture-to-output latency.

## Paper measurement checklist

- Record Jetson module, JetPack/L4T, VPI, CUDA, OpenCV, GStreamer, and camera.
- Record the named `nvpmodel` profile. IDs differ between modules.
- Run stock DVFS and locked-clock tests separately.
- Fix fan setting and ambient conditions.
- Warm up before three or more repeated runs.
- Include a 30-minute thermal-soak run.
- Capture `tegrastats` at a fixed interval.
- Report preview/encoder state and capture resolution.
- Preserve the raw stabilization CSV and system telemetry.

NVIDIA VPI supplies Harris, KLT, and perspective-warp primitives on supported
backends. Backend availability varies by module and VPI version, particularly
for PVA/VIC, so capability detection and per-backend ablations are required.
