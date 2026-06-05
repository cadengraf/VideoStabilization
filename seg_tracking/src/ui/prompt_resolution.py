"""Prompt-resolution helpers for the tracking UI flow."""

from threading import Thread

import torch

from ui.video_io import LatestFrameReader, read_first_frame, resize_frame, should_use_latest_frame_reader
from utils.mask_geometry import mask_to_bbox


def unique_masks_by_bbox(masks):
    """Deduplicate candidate masks cheaply so confirmation only shows distinct objects."""
    unique = []
    seen = set()
    for mask in masks:
        bbox = mask_to_bbox(mask)
        if bbox is None:
            continue
        key = tuple(bbox)
        if key in seen:
            continue
        seen.add(key)
        unique.append(mask)
    return unique


def resolve_text_prompt_to_bbox(frame, text_prompt, config):
    """Use BLIP-reranked candidates to auto-pick the best bbox for a text prompt."""
    from segmentors.everything_seg import EverythingSegmentation
    from segmentors.text_seg import TextSegmentation

    tracker_cfg = config["tracker"]
    runtime_cfg = config["runtime"]
    loading_cfg = config["loading"]
    model_device = "cuda" if torch.cuda.is_available() else "cpu"
    init_image_size = tracker_cfg.get("init_image_size", tracker_cfg["image_size"])
    text_segmentor = TextSegmentation(
        model_path=config["fastsam_model"],
        image_size=init_image_size,
        load_mode=loading_cfg["fastsam_shared"],
    )
    everything_segmentor = EverythingSegmentation(
        model_path=config["fastsam_model"],
        image_size=init_image_size,
        load_mode=loading_cfg["fastsam_shared"],
    )
    masks = []
    masks.extend(text_segmentor.segment(frame, text_prompt))
    if not runtime_cfg.get("disable_clip", False):
        from tracking.text_prompt_ranker import CaptionTextPromptRanker

        masks.extend(everything_segmentor.segment(frame))
        ranker = CaptionTextPromptRanker(
            device=model_device,
            clip_load_mode=loading_cfg["clip"],
            blip_caption_load_mode=loading_cfg["blip_caption"],
            blip_itm_load_mode=loading_cfg["blip_itm"],
        )
        masks = unique_masks_by_bbox(masks)
        masks = ranker.filter_scene_like_masks(frame, masks)
        masks = ranker.rerank_masks(frame, masks, text_prompt, score_all=True, semantic_only=True)
    else:
        masks = unique_masks_by_bbox(masks)
    masks = masks[:6]
    if len(masks) == 0:
        raise RuntimeError(f"No candidate masks survived text-prompt filtering for '{text_prompt}'.")
    selected_mask = masks[0]
    selected_bbox = mask_to_bbox(selected_mask)
    if selected_bbox is None:
        raise RuntimeError(f"Failed to derive a bbox from the selected text-prompt mask for '{text_prompt}'.")
    return None, selected_bbox, None


def _start_prewarm(prewarm, first_frame):
    """Run optional first-frame warmup while the prompt UI is open."""
    if not callable(prewarm):
        return None, {}
    state = {}

    def worker():
        try:
            prewarm(first_frame)
        except Exception as exc:
            state["error"] = exc

    thread = Thread(target=worker, daemon=True)
    thread.start()
    return thread, state


def _finish_prewarm(thread, state):
    """Wait for background warmup and return any non-fatal warmup error."""
    if thread is not None:
        thread.join()
    return state.get("error")


def _prepare_prompt_frame(frame, max_dim, frame_transform=None):
    frame = resize_frame(frame, max_dim=max_dim)
    if frame_transform is not None:
        frame = frame_transform(frame)
    return frame


def _read_prompt_frame(source, max_dim, frame_transform=None):
    """Read one prompt frame and return a live frame provider when appropriate."""
    if should_use_latest_frame_reader(source):
        reader = LatestFrameReader(source)

        def read_live_frame():
            ok, frame = reader.read(timeout=0.03)
            if not ok or frame is None:
                return None
            return _prepare_prompt_frame(frame, max_dim=max_dim, frame_transform=frame_transform)

        first_frame = None
        while first_frame is None:
            first_frame = read_live_frame()
        return first_frame, read_live_frame, reader
    first_frame = read_first_frame(source, max_dim=max_dim)
    if frame_transform is not None:
        first_frame = frame_transform(first_frame)
    return first_frame, None, None


def resolve_prompt(config, source, prewarm=None, frame_transform=None):
    """Resolve exactly one initialization prompt for the tracker."""
    prompt_cfg = config["prompt"]
    speech_cfg = config["speech"]
    first_frame, frame_provider, reader = _read_prompt_frame(
        source,
        config["tracker"]["image_size"],
        frame_transform=frame_transform,
    )
    prewarm_thread, prewarm_state = _start_prewarm(prewarm, first_frame)
    try:
        point = list(prompt_cfg["point"]) if prompt_cfg.get("point") is not None else None
        bbox = list(prompt_cfg["bbox"]) if prompt_cfg.get("bbox") is not None else None
        text_prompt = prompt_cfg.get("text_prompt")
        text_prompt = text_prompt.strip() if isinstance(text_prompt, str) and text_prompt else None
        prompt_count = sum([point is not None, bbox is not None, text_prompt is not None])
        if prompt_count > 1:
            raise ValueError("Config must set only one of prompt.point, prompt.bbox, or prompt.text_prompt.")

        prompt_frame = first_frame
        if point is None and bbox is None and text_prompt is None:
            from ui.prompt_ui import select_prompt_with_frame

            prompt_frame, point, bbox, text_prompt = select_prompt_with_frame(
                frame=first_frame,
                frame_provider=frame_provider,
                hold_key=speech_cfg["hold_key"],
                ambient_duration=speech_cfg["ambient_duration"],
                listen_timeout=speech_cfg["listen_timeout"],
                phrase_time_limit=speech_cfg["phrase_time_limit"],
            )

        if text_prompt is not None:
            point, bbox, text_prompt = resolve_text_prompt_to_bbox(prompt_frame, text_prompt, config)

        _finish_prewarm(prewarm_thread, prewarm_state)
        return prompt_frame, point, bbox, text_prompt
    finally:
        if reader is not None:
            reader.release()
