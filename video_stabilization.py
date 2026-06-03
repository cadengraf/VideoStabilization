import cv2
import numpy as np


SOURCE = "/dev/video0"
BACKEND = "v4l2"  # v4l2, gst-usb-mjpeg, gst-usb-yuyv, or gst-csi

CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480
CAPTURE_FPS = 30

ESTIMATE_WIDTH = 640
ESTIMATE_HEIGHT = 360
SMOOTHING = 0.8
BORDER_ZOOM = 1.06
TRANSLATION_ONLY = True
MAX_SHIFT = 80
MAX_ANGLE = 0.25

SHOW_SIDE_BY_SIDE = True
WRITE_OUTPUT = False
WRITE_SIDE_BY_SIDE = False
OUTPUT_FILE = "video_out.mp4"


def jetson_pipeline():
    device = SOURCE if str(SOURCE).startswith("/dev/") else f"/dev/video{SOURCE}"

    if BACKEND == "gst-usb-mjpeg":
        return (
            f"v4l2src device={device} io-mode=2 ! "
            f"image/jpeg,width={CAPTURE_WIDTH},height={CAPTURE_HEIGHT},"
            f"framerate={CAPTURE_FPS}/1 ! "
            "nvv4l2decoder mjpeg=1 ! nvvidconv ! "
            "video/x-raw,format=BGRx ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
        )

    if BACKEND == "gst-usb-yuyv":
        return (
            f"v4l2src device={device} io-mode=2 ! "
            f"video/x-raw,format=YUY2,width={CAPTURE_WIDTH},"
            f"height={CAPTURE_HEIGHT},framerate={CAPTURE_FPS}/1 ! "
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
        )

    sensor_id = int(SOURCE) if str(SOURCE).isdigit() else 0
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM),width={CAPTURE_WIDTH},height={CAPTURE_HEIGHT},"
        f"format=NV12,framerate={CAPTURE_FPS}/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def open_camera():
    if BACKEND == "v4l2":
        source = int(SOURCE) if str(SOURCE).isdigit() else SOURCE
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(jetson_pipeline(), cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {SOURCE!r} with {BACKEND!r}")

    return cap


def scaled_gray(frame):
    width, height = frame.shape[1], frame.shape[0]
    scale = min(ESTIMATE_WIDTH / width, ESTIMATE_HEIGHT / height, 1.0)
    estimate_size = (max(2, round(width * scale)), max(2, round(height * scale)))

    if estimate_size == (width, height):
        resized = frame
    else:
        resized = cv2.resize(frame, estimate_size, interpolation=cv2.INTER_AREA)

    return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), scale


def estimate_transform(prev_gray, curr_gray, scale):
    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=200,
        qualityLevel=0.01,
        minDistance=30,
        blockSize=3,
    )
    if prev_pts is None:
        return np.zeros(3, dtype=np.float32)

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
    if curr_pts is None or status is None:
        return np.zeros(3, dtype=np.float32)

    valid = np.where(status.ravel() == 1)[0]
    if len(valid) < 8:
        return np.zeros(3, dtype=np.float32)

    if TRANSLATION_ONLY:
        flow = curr_pts[valid] - prev_pts[valid]
        dx, dy = np.median(flow.reshape(-1, 2), axis=0) / scale
        if abs(dx) > MAX_SHIFT or abs(dy) > MAX_SHIFT:
            return np.zeros(3, dtype=np.float32)
        return np.array([dx, dy, 0.0], dtype=np.float32)

    matrix, _ = cv2.estimateAffinePartial2D(
        prev_pts[valid],
        curr_pts[valid],
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=500,
        confidence=0.99,
    )
    if matrix is None:
        return np.zeros(3, dtype=np.float32)

    dx = matrix[0, 2] / scale
    dy = matrix[1, 2] / scale
    angle = np.arctan2(matrix[1, 0], matrix[0, 0])

    if abs(dx) > MAX_SHIFT or abs(dy) > MAX_SHIFT or abs(angle) > MAX_ANGLE:
        return np.zeros(3, dtype=np.float32)

    return np.array([dx, dy, angle], dtype=np.float32)


def transform_matrix(transform, width, height):
    dx, dy, angle = transform
    matrix = np.zeros((2, 3), np.float32)
    matrix[0, 0] = BORDER_ZOOM * np.cos(angle)
    matrix[0, 1] = -BORDER_ZOOM * np.sin(angle)
    matrix[1, 0] = BORDER_ZOOM * np.sin(angle)
    matrix[1, 1] = BORDER_ZOOM * np.cos(angle)
    matrix[0, 2] = dx + (1.0 - BORDER_ZOOM) * width / 2
    matrix[1, 2] = dy + (1.0 - BORDER_ZOOM) * height / 2
    return matrix


def main():
    cap = open_camera()

    success, prev = cap.read()
    if not success or prev is None:
        cap.release()
        raise RuntimeError("Camera opened, but no frame was read")

    height, width = prev.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or CAPTURE_FPS
    output_size = (width * 2, height) if WRITE_SIDE_BY_SIDE else (width, height)

    writer = None
    if WRITE_OUTPUT:
        writer = cv2.VideoWriter(
            OUTPUT_FILE,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            output_size,
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not write to {OUTPUT_FILE!r}")

    print(f"Opened {SOURCE!r} with {BACKEND}: {width}x{height} at {fps:.1f} FPS")
    print(f"Estimating motion at up to {ESTIMATE_WIDTH}x{ESTIMATE_HEIGHT}")
    print("Press q or Esc to quit.")

    prev_gray, prev_scale = scaled_gray(prev)
    trajectory = np.zeros(3, dtype=np.float32)
    smoothed_trajectory = np.zeros(3, dtype=np.float32)

    while True:
        success, frame = cap.read()
        if not success or frame is None:
            break

        curr_gray, curr_scale = scaled_gray(frame)
        transform = estimate_transform(prev_gray, curr_gray, min(prev_scale, curr_scale))

        trajectory += transform
        smoothed_trajectory = SMOOTHING * smoothed_trajectory + (1.0 - SMOOTHING) * trajectory
        correction = smoothed_trajectory - trajectory

        stabilized = cv2.warpAffine(
            frame,
            transform_matrix(correction, width, height),
            (width, height),
            borderMode=cv2.BORDER_REPLICATE,
        )

        if SHOW_SIDE_BY_SIDE:
            preview = cv2.hconcat([frame, stabilized])
            if preview.shape[1] > 1920:
                preview = cv2.resize(preview, (preview.shape[1] // 2, preview.shape[0] // 2))
        else:
            preview = stabilized

        cv2.imshow("Affine Stabilization", preview)

        if writer is not None:
            output_frame = cv2.hconcat([frame, stabilized]) if WRITE_SIDE_BY_SIDE else stabilized
            writer.write(output_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

        prev_gray = curr_gray
        prev_scale = curr_scale

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
