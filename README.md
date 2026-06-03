# VideoStabilization

Classical real-time affine video stabilization with OpenCV.

Configuration lives at the top of `video_stabilization.py`:

```python
SOURCE = "/dev/video0"
BACKEND = "v4l2"
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480
CAPTURE_FPS = 30
ESTIMATE_WIDTH = 640
ESTIMATE_HEIGHT = 360
SMOOTHING = 0.8
BORDER_ZOOM = 1.06
TRANSLATION_ONLY = True
```

Run it with:

```bash
python video_stabilization.py
```

For a Jetson USB camera, set `BACKEND` to `gst-usb-mjpeg` or `gst-usb-yuyv`.
For a Jetson CSI camera, set `BACKEND` to `gst-csi` and `SOURCE` to the sensor
index, usually `0`.

Motion estimation is downscaled by default to fit inside `640x360`, while the
final affine warp preserves the captured output resolution. For Nano, start at
480p or light 720p. For Xavier/Orin, benchmark 720p30 and 1080p30 early.

If the image lags behind your hand motion, lower `SMOOTHING`. If edge artifacts
appear during fast movement, increase `BORDER_ZOOM` slightly.
