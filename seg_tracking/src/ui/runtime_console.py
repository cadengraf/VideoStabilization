"""Rich live console helpers for tracking sessions."""

from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _fmt_float(value, digits=3):
    """Format one optional float for display."""
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def _fmt_bbox(bbox):
    """Format one optional bbox for display."""
    if bbox is None:
        return "-"
    return "[" + ", ".join(str(int(v)) for v in bbox) + "]"


def _status_style(recovery_mode, missed_frames):
    """Choose one compact status color."""
    if missed_frames > 0:
        return "bold yellow"
    if str(recovery_mode).startswith("global"):
        return "bold cyan"
    if recovery_mode == "init":
        return "bold green"
    return "bold bright_green"


class TrackingRuntimeConsole:
    """Self-updating Rich console for tracking runtime state."""

    def __init__(self, source, output_path, config, startup_status=None):
        self.console = Console(stderr=True)
        self.source = str(source)
        self.output_path = str(output_path)
        self.config = config
        self.startup_status = startup_status or {}
        self._live = None
        self.enabled = bool(self.console.is_terminal and self.console.is_interactive)
        self._started = False

    def start(self):
        """Mark the console ready; actual live rendering starts on first tracked frame."""
        self._started = True

    def stop(self):
        """Stop the live console session."""
        if self._live is not None:
            self._live.stop()
            self._live = None
        self._started = False

    def update(self, tracked, display_fps=None):
        """Refresh the live panel from one tracked-frame payload."""
        if not self.enabled or not self._started:
            return
        renderable = self._render_tracking(tracked, display_fps=display_fps)
        if self._live is None:
            self._live = Live(
                renderable,
                console=self.console,
                refresh_per_second=4,
                transient=True,
                vertical_overflow="crop",
                auto_refresh=False,
                screen=True,
            )
            self._live.start()
            self._live.refresh()
            return
        self._live.update(renderable, refresh=True)

    def log(self, message, style=None):
        """Write one message without fighting the live renderer."""
        if self._live is not None:
            self.console.print(message, style=style)
            return
        self.console.print(message, style=style)

    def print_summary(self, frame_path, mask_path, overlay_path, output_path, debug_log_path=None):
        """Print a compact end-of-run summary."""
        table = Table.grid(padding=(0, 2))
        table.add_row("First Frame", "-" if frame_path is None else str(Path(frame_path)))
        table.add_row("Mask", "-" if mask_path is None else str(Path(mask_path)))
        table.add_row("Overlay", "-" if overlay_path is None else str(Path(overlay_path)))
        table.add_row("Tracked Video", "-" if output_path is None else str(Path(output_path)))
        if debug_log_path is not None:
            table.add_row("Debug Log", str(Path(debug_log_path)))
        self.console.print(Panel(table, title="Tracking Outputs", border_style="blue"))

    def _render_tracking(self, tracked, display_fps=None):
        """Render the current live tracking state."""
        recovery_mode = tracked.get("recovery_mode", "unknown")
        missed_frames = int(tracked.get("missed_frames", 0))
        reid_score = tracked.get("reid_score")
        bbox = tracked.get("bbox")
        debug_info = tracked.get("debug") or {}
        decision = debug_info.get("decision") or {}

        summary = Table.grid(padding=(0, 2))
        summary.add_row("State", Text(f"{recovery_mode}", style=_status_style(recovery_mode, missed_frames)))
        summary.add_row("Frame", str(tracked.get("frame_index", "-")))
        summary.add_row("FPS", _fmt_float(display_fps, digits=2))
        summary.add_row("Missed", str(missed_frames))
        summary.add_row("ReID", _fmt_float(reid_score, digits=4))
        summary.add_row("BBox", _fmt_bbox(bbox))

        session = Table.grid(padding=(0, 2))
        session.add_row("Source", self.source)
        session.add_row("Output", self.output_path)
        session.add_row("Save Output", str(bool(self.config["output"]["enabled"])).lower())
        session.add_row("Fast Mode", str(bool(self.config["runtime"]["fast"])).lower())
        session.add_row("Disable ReID", str(bool(self.config["runtime"]["disable_reid"])).lower())
        session.add_row("Draw Masks", str(bool(self.config["runtime"]["draw_masks"])).lower())
        session.add_row("Draw Boxes", str(bool(self.config["runtime"]["draw_bboxes"])).lower())
        session.add_row("Disable CLIP", str(bool(self.config["runtime"]["disable_clip"])).lower())
        session.add_row("Image Size", str(self.config["tracker"]["image_size"]))

        detail = Table.grid(padding=(0, 2))
        detail.add_row("Decision", str(decision.get("result", recovery_mode)))
        detail.add_row("Track ID", str(decision.get("selected_track_id", "-")))
        detail.add_row("Local Score", _fmt_float(decision.get("local_score"), digits=4))
        detail.add_row("Local Plausible", str(decision.get("local_plausible", "-")))
        detail.add_row("Local Threshold", _fmt_float(decision.get("local_threshold"), digits=4))

        startup = Table.grid(padding=(0, 2))
        for key, value in self.startup_status.items():
            startup.add_row(str(key), str(value))

        body = Group(summary, Text(""), session, Text(""), detail, Text(""), startup)
        return Panel(body, title="Tracking Runtime", border_style="green")
