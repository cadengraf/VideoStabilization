"""View a video source with mask metadata pulled from a tracking endpoint."""

from pathlib import Path
import json
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
SEG_TRACKING_DIR = ROOT_DIR / "seg_tracking"
SRC_DIR = SEG_TRACKING_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ui.track_endpoint import decode_mask_rle
from ui.video_io import open_video
from utils.config_loader import load_yaml_config, normalize_tracking_config, resolve_config_path


def load_viewer_config(argv):
    config_path = resolve_config_path(SEG_TRACKING_DIR, argv=argv)
    loaded_config = load_yaml_config(config_path)
    config = normalize_tracking_config(SEG_TRACKING_DIR, loaded_config)
    viewer = dict(config["runtime"].get("viewer", {}))
    viewer.setdefault("source", config["source"])
    viewer.setdefault("track_endpoint", "http://127.0.0.1:8765/track")
    viewer.setdefault("poll_interval", 0.03)
    return viewer


class TrackPoller:
    def __init__(self, endpoint, interval=0.03):
        self.endpoint = endpoint
        self.interval = max(0.01, float(interval))
        self.latest = None
        self.error = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="track-poller", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def snapshot(self):
        with self._lock:
            return self.latest, self.error

    def _run(self):
        while not self._stop.is_set():
            try:
                with urlopen(self.endpoint, timeout=1.0) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                with self._lock:
                    self.latest = payload
                    self.error = None
            except (OSError, URLError, json.JSONDecodeError) as exc:
                with self._lock:
                    self.error = str(exc)
            self._stop.wait(self.interval)


def draw_overlay(frame, payload):
    if not payload or payload.get("status") != "tracking":
        return frame

    display = frame.copy()
    mask = decode_mask_rle(payload.get("mask"))
    if mask is not None:
        if mask.shape[:2] != display.shape[:2]:
            mask = cv2.resize(mask, (display.shape[1], display.shape[0]), interpolation=cv2.INTER_NEAREST)
        color = np.zeros_like(display)
        color[:, :] = (0, 255, 0)
        display = np.where(mask[:, :, None] > 0, cv2.addWeighted(display, 0.62, color, 0.38, 0), display)

    bbox = payload.get("bbox")
    if bbox is not None and len(bbox) == 4:
        frame_shape = payload.get("frame_shape") or display.shape[:2]
        scale_x = display.shape[1] / max(1.0, float(frame_shape[1]))
        scale_y = display.shape[0] / max(1.0, float(frame_shape[0]))
        x1, y1, x2, y2 = bbox
        p1 = (int(round(x1 * scale_x)), int(round(y1 * scale_y)))
        p2 = (int(round(x2 * scale_x)), int(round(y2 * scale_y)))
        cv2.rectangle(display, p1, p2, (0, 255, 255), 2)

    label = (
        f"track frame {payload.get('frame_index', '-')} | "
        f"{payload.get('mode', '-')} | "
        f"tracking {payload.get('recent_tracking_fps') or payload.get('tracking_fps') or 0:.1f} fps"
    )
    cv2.putText(display, label, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    return display


def main(argv=None):
    config = load_viewer_config(sys.argv[1:] if argv is None else argv)
    _source, capture = open_video(config["source"])
    poller = TrackPoller(config["track_endpoint"], interval=config["poll_interval"])
    poller.start()
    window = "Tracking Endpoint Viewer"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue
            payload, error = poller.snapshot()
            display = draw_overlay(frame, payload)
            if error and payload is None:
                cv2.putText(display, f"endpoint: {error}", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        poller.stop()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
