import cv2
import numpy as np


SOURCE = "/dev/video0"
WIDTH = 640
HEIGHT = 480
FPS = 30

CONFIG_PATH = "/home/megrad/Documents/GitHub/seg_tracking/configs/runtime.yaml"

TARGET_BOX_SIZE = 120
MAX_FEATURES = 120
MIN_FEATURES = 18
MAX_LK_ERROR = 18.0
FORWARD_BACKWARD_MAX_ERROR = 1.5

LOCK_SMOOTHING = 0.65
MAX_STEP = 24
BORDER_ZOOM = 1.08

WINDOW = "target lock flow"


def load_config_point():
    point = None
    try:
        import yaml

        with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
        prompt = config.get("prompt", {})
        if prompt.get("point") is not None:
            point = tuple(prompt["point"])
    except (OSError, ImportError, TypeError, ValueError):
        point = None
    return point


def open_camera():
    source = int(SOURCE) if str(SOURCE).isdigit() else SOURCE
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {SOURCE!r}")
    return cap


def clamp_point(point, width, height):
    x = max(0, min(int(point[0]), width - 1))
    y = max(0, min(int(point[1]), height - 1))
    return np.array([x, y], dtype=np.float32)


def point_box(point, width, height):
    size = min(TARGET_BOX_SIZE, width // 2, height // 2)
    x = int(point[0] - size / 2)
    y = int(point[1] - size / 2)
    x = max(0, min(x, width - size))
    y = max(0, min(y, height - size))
    return x, y, size, size


def detect_features(gray, box):
    x, y, w, h = box
    mask = np.zeros_like(gray)
    mask[y:y + h, x:x + w] = 255
    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_FEATURES,
        qualityLevel=0.01,
        minDistance=6,
        blockSize=5,
        mask=mask,
    )


def track_points(prev_gray, gray, points):
    if points is None or len(points) == 0:
        return None, None

    next_pts, status, error = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if next_pts is None or status is None:
        return None, None

    tracked = status.reshape(-1) > 0
    if error is not None:
        tracked &= error.reshape(-1) <= MAX_LK_ERROR

    old = points.reshape(-1, 2)[tracked]
    new = next_pts.reshape(-1, 2)[tracked]
    if len(new) == 0:
        return None, None

    back_pts, back_status, _ = cv2.calcOpticalFlowPyrLK(
        gray,
        prev_gray,
        new.reshape(-1, 1, 2),
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if back_pts is None or back_status is None:
        return None, None

    fb_error = np.linalg.norm(back_pts.reshape(-1, 2) - old, axis=1)
    good = (back_status.reshape(-1) > 0) & (fb_error <= FORWARD_BACKWARD_MAX_ERROR)
    old = old[good]
    new = new[good]
    if len(new) == 0:
        return None, None
    return old.astype(np.float32), new.astype(np.float32)


def target_from_points(points, fallback):
    if points is None or len(points) < MIN_FEATURES:
        return fallback.copy()
    return np.median(points, axis=0).astype(np.float32)


def lock_matrix(offset, width, height):
    return np.array(
        [
            [BORDER_ZOOM, 0, offset[0] + (1.0 - BORDER_ZOOM) * width / 2],
            [0, BORDER_ZOOM, offset[1] + (1.0 - BORDER_ZOOM) * height / 2],
        ],
        dtype=np.float32,
    )


def draw_crosshair(frame, color):
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    cv2.line(frame, (cx - 20, cy), (cx + 20, cy), color, 1)
    cv2.line(frame, (cx, cy - 20), (cx, cy + 20), color, 1)


def draw_target(frame, point, box):
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.circle(frame, tuple(np.round(point).astype(int)), 5, (0, 0, 255), -1)


def label(frame, text):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame


def make_grid(raw, flow, lock, centered):
    top = cv2.hconcat([label(raw, "1 raw / click target"), label(flow, "2 optical flow")])
    bottom = cv2.hconcat([label(lock, "3 target error"), label(centered, "4 centered output")])
    return cv2.vconcat([top, bottom])


def main():
    cap = open_camera()
    success, frame = cap.read()
    if not success or frame is None:
        cap.release()
        raise RuntimeError("Camera opened, but no frame was read")

    height, width = frame.shape[:2]
    selected = {"point": load_config_point()}

    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        selected["point"] = (x % width, y % height)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    target = clamp_point(selected["point"] or (width / 2, height / 2), width, height)
    box = point_box(target, width, height)
    points = detect_features(gray, box)
    smoothed_offset = np.zeros(2, dtype=np.float32)
    last_selected = selected["point"]

    print("Left-click any panel to select a single target point. Press q or Esc to quit.")

    while True:
        success, frame = cap.read()
        if not success or frame is None:
            break

        next_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if selected["point"] != last_selected:
            target = clamp_point(selected["point"], width, height)
            box = point_box(target, width, height)
            points = detect_features(next_gray, box)
            smoothed_offset[:] = 0
            last_selected = selected["point"]

        old_pts, new_pts = track_points(gray, next_gray, points)
        if new_pts is not None and len(new_pts) >= MIN_FEATURES:
            target = target_from_points(new_pts, target)
            box = point_box(target, width, height)
            points = new_pts.reshape(-1, 1, 2)
        else:
            points = detect_features(next_gray, box)

        desired_offset = np.array([width / 2, height / 2], dtype=np.float32) - target
        next_offset = LOCK_SMOOTHING * smoothed_offset + (1.0 - LOCK_SMOOTHING) * desired_offset
        smoothed_offset += np.clip(next_offset - smoothed_offset, -MAX_STEP, MAX_STEP)

        centered = cv2.warpAffine(
            frame,
            lock_matrix(smoothed_offset, width, height),
            (width, height),
            borderMode=cv2.BORDER_REPLICATE,
        )

        raw = frame.copy()
        flow = frame.copy()
        lock = frame.copy()

        draw_crosshair(raw, (255, 255, 255))
        draw_target(raw, target, box)

        if old_pts is not None and new_pts is not None:
            for old, new in zip(old_pts, new_pts):
                p0 = tuple(np.round(old).astype(int))
                p1 = tuple(np.round(new).astype(int))
                cv2.line(flow, p0, p1, (0, 255, 0), 1)
                cv2.circle(flow, p1, 2, (0, 0, 255), -1)

        draw_crosshair(lock, (255, 255, 255))
        draw_target(lock, target, box)
        center = (width // 2, height // 2)
        cv2.line(lock, tuple(np.round(target).astype(int)), center, (0, 0, 255), 2)

        draw_crosshair(centered, (0, 255, 0))
        cv2.imshow(WINDOW, make_grid(raw, flow, lock, centered))

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

        gray = next_gray

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
