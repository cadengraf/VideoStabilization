"""Interactive first-frame prompt selection helpers."""

import cv2
import numpy as np

from speech_to_text import HoldToTalkController, SpeechListener
from utils.draw_mask import draw_mask_on_image


def select_prompt_with_frame(
    frame=None,
    frame_provider=None,
    hold_key="l",
    ambient_duration=0.2,
    listen_timeout=5.0,
    phrase_time_limit=5.0,
):
    """Let the user choose a prompt from a static frame or live frame provider."""
    window_name = "Select Tracking Prompt"
    ctrl_flag = getattr(cv2, "EVENT_FLAG_CTRLKEY", 8)
    state = {
        "point": None,
        "bbox_start": None,
        "bbox_current": None,
        "bbox_final": None,
        "display_frame": None if frame is None else frame.copy(),
        "frozen_frame": None,
    }

    def current_frame():
        if state["frozen_frame"] is not None:
            return state["frozen_frame"]
        if callable(frame_provider):
            next_frame = frame_provider()
            if next_frame is not None:
                state["display_frame"] = next_frame
        return state["display_frame"]

    def freeze_current_frame():
        active_frame = current_frame()
        if active_frame is None:
            return None
        state["frozen_frame"] = active_frame.copy()
        return state["frozen_frame"]

    def on_mouse(event, x, y, flags, _param):
        ctrl_down = bool(flags & ctrl_flag)
        if event == cv2.EVENT_LBUTTONDOWN and not ctrl_down:
            frozen_frame = freeze_current_frame()
            if frozen_frame is None:
                return
            state["point"] = [x, y]
            print(f"Selected point: {state['point']} on {frozen_frame.shape[1]}x{frozen_frame.shape[0]}")
            state["bbox_start"] = None
            state["bbox_current"] = None
            state["bbox_final"] = None
        elif event == cv2.EVENT_LBUTTONDOWN and ctrl_down:
            frozen_frame = freeze_current_frame()
            if frozen_frame is None:
                return
            state["point"] = None
            state["bbox_start"] = (x, y)
            state["bbox_current"] = (x, y)
            state["bbox_final"] = None
        elif event == cv2.EVENT_MOUSEMOVE and state["bbox_start"] is not None:
            state["bbox_current"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["bbox_start"] is not None:
            state["bbox_current"] = (x, y)
            x1, y1 = state["bbox_start"]
            x2, y2 = state["bbox_current"]
            left = min(x1, x2)
            top = min(y1, y2)
            right = max(x1, x2)
            bottom = max(y1, y2)
            state["bbox_start"] = None
            state["bbox_current"] = None
            if right - left >= 4 and bottom - top >= 4:
                state["bbox_final"] = [left, top, right, bottom]

    def render_frame():
        active_frame = current_frame()
        if active_frame is None:
            return
        display = active_frame.copy()
        cv2.putText(
            display,
            "Left click: point | Ctrl+drag: bbox | Hold l: speech | q: cancel",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
        )
        if state["point"] is not None:
            cv2.circle(display, tuple(state["point"]), 8, (0, 0, 255), -1)
        if state["bbox_start"] is not None and state["bbox_current"] is not None:
            x1, y1 = state["bbox_start"]
            x2, y2 = state["bbox_current"]
            cv2.rectangle(display, (x1, y1), (x2, y2), (255, 255, 0), 2)
        elif state["bbox_final"] is not None:
            x1, y1, x2, y2 = state["bbox_final"]
            cv2.rectangle(display, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.imshow(window_name, display)

    listener = SpeechListener(
        ambient_duration=ambient_duration,
        listen_timeout=listen_timeout,
        phrase_time_limit=phrase_time_limit,
    )
    controller = HoldToTalkController(listener=listener, hold_key=hold_key)

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)
    controller.start_key_listener()

    try:
        while True:
            render_frame()
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                raise RuntimeError("Prompt selection cancelled.")

            if state["point"] is not None:
                return state["frozen_frame"], state["point"], None, None
            if state["bbox_final"] is not None:
                return state["frozen_frame"], None, state["bbox_final"], None
            if controller.is_hold_active():
                frozen_frame = freeze_current_frame()
                if frozen_frame is None:
                    continue
                text_prompt = controller.transcribe_once_while_held(refresh_callback=render_frame).strip()
                if not text_prompt:
                    print("Speech prompt was empty. Try again.")
                    state["frozen_frame"] = None
                    continue
                return frozen_frame, None, None, text_prompt
    finally:
        controller.stop_key_listener()
        cv2.destroyWindow(window_name)


def select_prompt(frame, hold_key="l", ambient_duration=0.2, listen_timeout=5.0, phrase_time_limit=5.0):
    """Let the user choose a point, bbox, or spoken text prompt from one static frame."""
    _frame, point, bbox, text_prompt = select_prompt_with_frame(
        frame=frame,
        hold_key=hold_key,
        ambient_duration=ambient_duration,
        listen_timeout=listen_timeout,
        phrase_time_limit=phrase_time_limit,
    )
    return point, bbox, text_prompt


def select_mask_candidate(frame, masks, prompt_text="object"):
    """Let the user click the intended candidate mask from a set of text-prompt masks."""
    if masks is None or len(masks) == 0:
        raise RuntimeError(f"No candidate masks returned for prompt '{prompt_text}'.")
    if len(masks) == 1:
        return masks[0]

    window_name = "Confirm Text Prompt Target"
    selected_index = {"value": None}
    colors = [
        (0, 255, 0),
        (255, 255, 0),
        (0, 165, 255),
        (255, 0, 255),
        (255, 0, 0),
        (0, 255, 255),
    ]

    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for index, mask in enumerate(masks):
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x] > 0:
                selected_index["value"] = index
                return

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            display = frame.copy()
            cv2.putText(
                display,
                f"Prompt: {prompt_text} | Click the intended mask | q: cancel",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
            for index, mask in enumerate(masks):
                color = colors[index % len(colors)]
                display = draw_mask_on_image(display, mask, color=color, alpha=0.35)
                ys, xs = np.where(mask > 0)
                if len(xs) == 0 or len(ys) == 0:
                    continue
                cx = int(xs.mean())
                cy = int(ys.mean())
                cv2.putText(
                    display,
                    str(index + 1),
                    (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2,
                )

            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                raise RuntimeError("Text prompt candidate selection cancelled.")
            if selected_index["value"] is not None:
                return masks[selected_index["value"]]
    finally:
        cv2.destroyWindow(window_name)
