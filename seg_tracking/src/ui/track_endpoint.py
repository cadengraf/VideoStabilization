"""HTTP helpers for publishing and viewing live tracking masks."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import numpy as np


def encode_mask_rle(mask, bbox=None):
    """Encode a binary mask crop as row-major run lengths."""
    full_shape = [int(mask.shape[0]), int(mask.shape[1])]
    offset = [0, 0]
    if bbox is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, min(x1, mask.shape[1]))
        x2 = max(0, min(x2, mask.shape[1]))
        y1 = max(0, min(y1, mask.shape[0]))
        y2 = max(0, min(y2, mask.shape[0]))
        if x2 > x1 and y2 > y1:
            mask = mask[y1:y2, x1:x2]
            offset = [x1, y1]

    binary = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    flat = binary.ravel()
    if flat.size == 0:
        return {"shape": list(binary.shape), "full_shape": full_shape, "offset": offset, "start": 0, "counts": []}

    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    return {
        "shape": [int(binary.shape[0]), int(binary.shape[1])],
        "full_shape": full_shape,
        "offset": offset,
        "start": int(flat[0]),
        "counts": (ends - starts).astype(int).tolist(),
    }


def decode_mask_rle(mask_payload):
    """Decode an RLE mask payload into a full-frame uint8 mask."""
    if not mask_payload or mask_payload.get("encoding") != "rle":
        return None
    shape = mask_payload.get("shape")
    counts = mask_payload.get("counts")
    if not shape or not counts:
        return None

    value = int(mask_payload.get("start", 0))
    runs = []
    for count in counts:
        runs.append(np.full(int(count), value, dtype=np.uint8))
        value = 1 - value
    flat = np.concatenate(runs) if runs else np.array([], dtype=np.uint8)
    expected = int(shape[0]) * int(shape[1])
    if flat.size != expected:
        return None
    decoded = flat.reshape((int(shape[0]), int(shape[1]))) * 255

    full_shape = mask_payload.get("full_shape")
    offset = mask_payload.get("offset", [0, 0])
    if not full_shape:
        return decoded

    full = np.zeros((int(full_shape[0]), int(full_shape[1])), dtype=np.uint8)
    x, y = int(offset[0]), int(offset[1])
    height, width = decoded.shape[:2]
    x2 = min(full.shape[1], x + width)
    y2 = min(full.shape[0], y + height)
    if x < x2 and y < y2:
        full[y:y2, x:x2] = decoded[: y2 - y, : x2 - x]
    return full


def _parse_endpoint(address):
    if ":" not in address:
        raise ValueError("runtime.object_tracking.track_endpoint must be HOST:PORT, for example 0.0.0.0:8765")
    host, port_text = address.rsplit(":", 1)
    host = host.strip() or "0.0.0.0"
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError("runtime.object_tracking.track_endpoint port must be an integer") from exc
    if port <= 0 or port > 65535:
        raise ValueError("runtime.object_tracking.track_endpoint port must be between 1 and 65535")
    return host, port


class TrackEndpointPublisher:
    """Expose the newest tracking result over a tiny HTTP endpoint."""

    def __init__(self, address, source):
        host, port = _parse_endpoint(address)
        self.source = str(source)
        self._latest = {
            "source": self.source,
            "status": "starting",
            "message": "No tracking frame has been published yet.",
        }
        self._lock = threading.Lock()
        self._condition = threading.Condition()
        self._pending = None
        self._closed = False

        publisher = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in {"/", "/health"}:
                    self._send_json({"ok": True, "source": publisher.source})
                    return
                if self.path.startswith("/track"):
                    with publisher._lock:
                        payload = dict(publisher._latest)
                    self._send_json(payload)
                    return
                self.send_error(404, "Not found")

            def log_message(self, _format, *_args):
                return

            def _send_json(self, payload):
                data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server_thread = threading.Thread(target=self.server.serve_forever, name="track-endpoint", daemon=True)
        self.encoder_thread = threading.Thread(target=self._encode_loop, name="track-endpoint-encoder", daemon=True)

    @property
    def url(self):
        host, port = self.server.server_address
        return f"http://{host}:{port}/track"

    def start(self):
        self.server_thread.start()
        self.encoder_thread.start()

    def publish(self, tracked, tracking_fps, recent_tracking_fps):
        frame = tracked["frame"]
        snapshot = {
            "source": self.source,
            "status": "tracking",
            "timestamp": time.time(),
            "frame_index": int(tracked["frame_index"]),
            "frame_shape": [int(frame.shape[0]), int(frame.shape[1])],
            "bbox": None if tracked.get("bbox") is None else [int(v) for v in tracked["bbox"]],
            "mode": str(tracked.get("recovery_mode", "local")),
            "missed_frames": int(tracked["missed_frames"]),
            "reid_score": None if tracked.get("reid_score") is None else float(tracked["reid_score"]),
            "tracking_fps": None if tracking_fps is None else float(tracking_fps),
            "recent_tracking_fps": None if recent_tracking_fps is None else float(recent_tracking_fps),
            "mask": tracked["mask"],
        }
        with self._condition:
            self._pending = snapshot
            self._condition.notify()

    def _encode_loop(self):
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._closed:
                    return
                snapshot = self._pending
                self._pending = None

            mask = snapshot.pop("mask")
            snapshot["mask"] = {
                "encoding": "rle",
                **encode_mask_rle(mask, bbox=snapshot.get("bbox")),
            }
            with self._lock:
                self._latest = snapshot

    def stop(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self.encoder_thread.join(timeout=1.0)
        with self._lock:
            self._latest = {
                "source": self.source,
                "status": "stopped",
                "message": "Tracking endpoint stopped.",
            }
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=1.0)
