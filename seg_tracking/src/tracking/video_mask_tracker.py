"""Core tracker that combines FastSAM proposals with configurable appearance-based ReID."""

from pathlib import Path
import time

import cv2
import numpy as np
import torch

from segmentors.bbox_seg import BBoxSegmentation
from segmentors.everything_seg import EverythingSegmentation
from segmentors.point_seg import PointSegmentation
from segmentors.text_seg import TextSegmentation
from tracking.dinov3.dinov3_mask_tracker import DINOv3MaskTracker
from tracking.embeddings import CombinedEmbeddingService
from tracking.optical_flow_tracker import OpticalFlowTracker
from ui.video_io import LatestFrameReader, is_live_video_source, open_video, read_capture_frame, resolve_video_source, resize_frame
from utils.mask_geometry import bbox_area, bbox_iou, center_distance, clamp_bbox, expand_bbox, mask_iou, mask_to_bbox


class VideoMaskTracker:
    """Track a single object mask across frames using local search and guarded recovery."""

    @staticmethod
    def load_config(config_path=None, root_dir=None):
        """Load and normalize one config file or a config directory bundle."""
        from utils.config_loader import default_config_path, load_yaml_config, normalize_tracking_config

        resolved_root = Path.cwd() if root_dir is None else Path(root_dir).expanduser().resolve()
        resolved_path = default_config_path(resolved_root) if config_path is None else Path(config_path).expanduser()
        return normalize_tracking_config(resolved_root, load_yaml_config(resolved_path))

    @staticmethod
    def config_to_init_kwargs(config, effective_fps=30.0):
        """Translate a normalized config mapping into tracker constructor kwargs."""
        tracker_cfg = config["tracker"]
        runtime_cfg = config["runtime"]
        loading_cfg = config["loading"]
        max_missed_frames = max(1, int(round(float(tracker_cfg["max_missed_seconds"]) * float(effective_fps))))
        return {
            "model_path": config["fastsam_model"],
            "segmentation_backend": config["segmentation_backend"],
            "dinov3_tracking_model_name": config["dinov3_tracking_model_name"],
            "dinov3_tracking_topk": tracker_cfg["dinov3_tracking_topk"],
            "dinov3_tracking_temperature": tracker_cfg["dinov3_tracking_temperature"],
            "dinov3_tracking_neighborhood_size": tracker_cfg["dinov3_tracking_neighborhood_size"],
            "dinov3_tracking_mask_threshold": tracker_cfg["dinov3_tracking_mask_threshold"],
            "dinov3_tracking_context_frames": tracker_cfg["dinov3_tracking_context_frames"],
            "image_size": tracker_cfg["image_size"],
            "bbox_margin": tracker_cfg["bbox_margin"],
            "max_missed_frames": max_missed_frames,
            "max_missed_seconds": tracker_cfg["max_missed_seconds"],
            "pose_change_tolerance": tracker_cfg["pose_change_tolerance"],
            "reid_model_name": tracker_cfg["reid_model_name"],
            "reid_threshold": tracker_cfg["reid_threshold"],
            "recovery_reid_threshold": tracker_cfg["recovery_reid_threshold"],
            "reid_update_rate": tracker_cfg["reid_update_rate"],
            "reid_memory_size": tracker_cfg["reid_memory_size"],
            "global_recovery_min_stale": tracker_cfg["global_recovery_min_stale"],
            "global_motion_gate": tracker_cfg["global_motion_gate"],
            "global_confirm_frames": tracker_cfg["global_confirm_frames"],
            "global_confirm_iou": tracker_cfg["global_confirm_iou"],
            "local_top_k": tracker_cfg["local_top_k"],
            "global_top_k": tracker_cfg["global_top_k"],
            "global_recovery_stride": tracker_cfg["global_recovery_stride"],
            "local_switch_min_score_margin": tracker_cfg["local_switch_min_score_margin"],
            "local_switch_max_continuity": tracker_cfg["local_switch_max_continuity"],
            "local_switch_catastrophic_continuity": tracker_cfg["local_switch_catastrophic_continuity"],
            "local_switch_score_boost": tracker_cfg["local_switch_score_boost"],
            "local_switch_threshold_boost": tracker_cfg["local_switch_threshold_boost"],
            "local_switch_no_continuity_score_margin": tracker_cfg["local_switch_no_continuity_score_margin"],
            "local_switch_max_identity_gap": tracker_cfg["local_switch_max_identity_gap"],
            "local_switch_min_anchor_similarity": tracker_cfg["local_switch_min_anchor_similarity"],
            "local_switch_min_memory_similarity": tracker_cfg["local_switch_min_memory_similarity"],
            "local_switch_min_clip_floor": tracker_cfg["local_switch_min_clip_floor"],
            "global_recovery_motion_relax_medium": tracker_cfg["global_recovery_motion_relax_medium"],
            "global_recovery_motion_relax_high": tracker_cfg["global_recovery_motion_relax_high"],
            "global_recovery_overlap_relax": tracker_cfg["global_recovery_overlap_relax"],
            "global_recovery_min_anchor_similarity": tracker_cfg["global_recovery_min_anchor_similarity"],
            "global_recovery_min_support_score": tracker_cfg["global_recovery_min_support_score"],
            "global_recovery_max_identity_gap": tracker_cfg["global_recovery_max_identity_gap"],
            "global_recovery_max_identity_gap_high_motion": tracker_cfg["global_recovery_max_identity_gap_high_motion"],
            "optical_flow": tracker_cfg["optical_flow"],
            "disable_reid": runtime_cfg["disable_reid"],
            "disable_clip": runtime_cfg["disable_clip"],
            "debug": runtime_cfg["debug_tracking"],
            "live_drop_stale_frames": runtime_cfg["live_drop_stale_frames"],
            "live_max_grab_frames": runtime_cfg["live_max_grab_frames"],
            "loading": loading_cfg,
            "local_tracking": config["local_tracking"],
            "recovery": config["recovery"],
            "scoring": config["scoring"],
        }

    @classmethod
    def from_config_dict(cls, config, effective_fps=30.0, **overrides):
        """Build a tracker from a normalized config mapping, with optional explicit overrides."""
        init_kwargs = cls.config_to_init_kwargs(config, effective_fps=effective_fps)
        init_kwargs.update(overrides)
        return cls(**init_kwargs)

    @classmethod
    def from_config(cls, config_path=None, root_dir=None, effective_fps=30.0, **overrides):
        """Build a tracker directly from one config file or a config directory bundle."""
        config = cls.load_config(config_path=config_path, root_dir=root_dir)
        return cls.from_config_dict(config, effective_fps=effective_fps, **overrides)

    def __init__(
        self,
        model_path="FastSAM-s.pt",
        segmentation_backend="fastsam",
        dinov3_tracking_model_name="vit_small_patch16_dinov3",
        dinov3_tracking_topk=5,
        dinov3_tracking_temperature=0.2,
        dinov3_tracking_neighborhood_size=12,
        dinov3_tracking_mask_threshold=0.5,
        dinov3_tracking_context_frames=2,
        bbox_margin=0.2,
        max_missed_frames=10,
        max_missed_seconds=None,
        image_size=None,
        pose_change_tolerance="medium",
        reid_model_name="efficientnet_b0",
        reid_threshold=0.5,
        recovery_reid_threshold=0.6,
        reid_update_rate=0.1,
        global_recovery_min_stale=2,
        global_motion_gate=2.5,
        global_confirm_frames=2,
        global_confirm_iou=0.2,
        local_top_k=4,
        global_top_k=3,
        global_recovery_stride=2,
        local_switch_min_score_margin=0.2,
        local_switch_max_continuity=0.42,
        local_switch_catastrophic_continuity=0.14,
        local_switch_score_boost=0.04,
        local_switch_threshold_boost=0.08,
        local_switch_no_continuity_score_margin=0.55,
        local_switch_max_identity_gap=0.08,
        local_switch_min_anchor_similarity=0.78,
        local_switch_min_memory_similarity=0.72,
        local_switch_min_clip_floor=0.24,
        global_recovery_motion_relax_medium=0.02,
        global_recovery_motion_relax_high=0.05,
        global_recovery_overlap_relax=0.03,
        global_recovery_min_anchor_similarity=0.48,
        global_recovery_min_support_score=0.2,
        global_recovery_max_identity_gap=0.12,
        global_recovery_max_identity_gap_high_motion=0.08,
        optical_flow=None,
        warmup_local_frames=4,
        local_motion_gate=1.15,
        area_reference_update_rate=0.2,
        reid_memory_size=20,
        disable_reid=False,
        disable_clip=False,
        debug=False,
        debug_top_k=3,
        live_drop_stale_frames=True,
        live_max_grab_frames=8,
        loading=None,
        local_tracking=None,
        recovery=None,
        scoring=None,
    ):
        self.loading = {
            "fastsam_shared": "startup",
            "fastsam_tracking": "startup",
            "dinov3_tracking": "startup",
            "reid_appearance": "startup",
            "clip": "startup",
            "blip_caption": "startup",
            "blip_itm": "startup",
        }
        if loading:
            self.loading.update({key: str(value).lower() for key, value in loading.items()})
        self.local_tracking = local_tracking or {}
        self.recovery = recovery or {}
        self.scoring = scoring or {}
        self.image_size = image_size
        self.segmentation_backend = str(segmentation_backend).strip().lower()
        self.pose_change_tolerance = str(pose_change_tolerance).strip().lower()
        model_device = "cuda" if torch.cuda.is_available() else "cpu"
        shared_clip = None
        self.disable_clip = bool(disable_clip)
        if not disable_reid and not self.disable_clip:
            from tracking.clip import ClipService

            shared_clip = ClipService(
                model_name="openai/clip-vit-base-patch32",
                device=model_device,
                load_mode=self.loading["clip"],
            )
        self.point_segmentor = PointSegmentation(
            model_path=model_path,
            image_size=image_size,
            load_mode=self.loading["fastsam_shared"],
        )
        self.bbox_segmentor = BBoxSegmentation(
            model_path=model_path,
            image_size=image_size,
            load_mode=self.loading["fastsam_shared"],
        )
        self.everything_segmentor = EverythingSegmentation(
            model_path=model_path,
            image_size=image_size,
            load_mode=self.loading["fastsam_shared"],
        )
        if self.segmentation_backend == "fastsam":
            # Keep a dedicated FastSAM instance for streaming track() calls so recovery
            # segmentation never re-enters the same Ultralytics predictor state.
            self.tracking_segmentor = EverythingSegmentation(
                model_path=model_path,
                image_size=image_size,
                use_shared_model=False,
                load_mode=self.loading["fastsam_tracking"],
            )
        elif self.segmentation_backend == "dinov3":
            self.tracking_segmentor = DINOv3MaskTracker(
                model_name=dinov3_tracking_model_name,
                device=model_device,
                image_size=image_size,
                load_mode=self.loading["dinov3_tracking"],
                topk=dinov3_tracking_topk,
                temperature=dinov3_tracking_temperature,
                neighborhood_size=dinov3_tracking_neighborhood_size,
                mask_threshold=dinov3_tracking_mask_threshold,
                max_context_frames=dinov3_tracking_context_frames,
            )
        else:
            raise ValueError("base_tracker must resolve to one of: dinov3, fastsam")
        self.text_segmentor = TextSegmentation(
            model_path=model_path,
            image_size=image_size,
            load_mode=self.loading["fastsam_shared"],
        )
        self.text_prompt_ranker = None
        if not self.disable_clip:
            from tracking.text_prompt_ranker import CaptionTextPromptRanker

            self.text_prompt_ranker = CaptionTextPromptRanker(
                device=model_device,
                clip_service=shared_clip,
                clip_load_mode=self.loading["clip"],
                blip_caption_load_mode=self.loading["blip_caption"],
                blip_itm_load_mode=self.loading["blip_itm"],
            )
        self.disable_reid = bool(disable_reid)
        self.live_drop_stale_frames = bool(live_drop_stale_frames)
        self.live_max_grab_frames = max(1, int(live_max_grab_frames))
        self.reid = (
            None
            if self.disable_reid
            else CombinedEmbeddingService(
                model_name=reid_model_name,
                update_rate=reid_update_rate,
                clip_service=shared_clip,
                enable_clip_image=False,
                appearance_load_mode=self.loading["reid_appearance"],
                clip_load_mode=self.loading["clip"],
            )
        )
        self.bbox_margin = bbox_margin
        self.max_missed_frames = max_missed_frames
        self.max_missed_seconds = None if max_missed_seconds is None else max(0.1, float(max_missed_seconds))
        self.reid_threshold = float(reid_threshold)
        self.recovery_reid_threshold = float(recovery_reid_threshold)
        self.global_recovery_min_stale = max(1, int(global_recovery_min_stale))
        self.global_motion_gate = float(global_motion_gate)
        self.global_confirm_frames = max(1, int(global_confirm_frames))
        self.global_confirm_iou = float(global_confirm_iou)
        self.local_top_k = max(1, int(local_top_k))
        self.global_top_k = max(1, int(global_top_k))
        self.global_recovery_stride = max(1, int(global_recovery_stride))
        self.local_switch_min_score_margin = float(local_switch_min_score_margin)
        self.local_switch_max_continuity = float(local_switch_max_continuity)
        self.local_switch_catastrophic_continuity = float(local_switch_catastrophic_continuity)
        self.local_switch_score_boost = float(local_switch_score_boost)
        self.local_switch_threshold_boost = float(local_switch_threshold_boost)
        self.local_switch_no_continuity_score_margin = float(local_switch_no_continuity_score_margin)
        self.local_switch_max_identity_gap = float(local_switch_max_identity_gap)
        self.local_switch_min_anchor_similarity = float(local_switch_min_anchor_similarity)
        self.local_switch_min_memory_similarity = float(local_switch_min_memory_similarity)
        self.local_switch_min_clip_floor = float(local_switch_min_clip_floor)
        self.global_recovery_motion_relax_medium = float(global_recovery_motion_relax_medium)
        self.global_recovery_motion_relax_high = float(global_recovery_motion_relax_high)
        self.global_recovery_overlap_relax = float(global_recovery_overlap_relax)
        self.global_recovery_min_anchor_similarity = float(global_recovery_min_anchor_similarity)
        self.global_recovery_min_support_score = float(global_recovery_min_support_score)
        self.global_recovery_max_identity_gap = float(global_recovery_max_identity_gap)
        self.global_recovery_max_identity_gap_high_motion = float(global_recovery_max_identity_gap_high_motion)
        self.warmup_local_frames = max(0, int(warmup_local_frames))
        self.local_motion_gate = float(local_motion_gate)
        self.area_reference_update_rate = float(area_reference_update_rate)
        self.reid_memory_size = max(1, int(reid_memory_size))
        self.optical_flow = OpticalFlowTracker.from_config(optical_flow)
        self.debug = bool(debug)
        self.debug_top_k = max(1, int(debug_top_k))
        self._last_debug = None
        self._local_track_id = None
        self._local_track_ready = False

    def _build_live_decision(self, **fields):
        """Build a lightweight always-on decision payload for the runtime console."""
        return {
            "local": None,
            "global": None,
            "decision": fields,
        }

    @staticmethod
    def _source_payload(source):
        """Return a stable source value for yielded tracking payloads."""
        return Path(source) if isinstance(source, (str, Path)) else source

    def runtime_status(self, probe_reid=False):
        """Report tracker/runtime state useful for debugging embedding availability."""
        status = {
            "disable_reid": self.disable_reid,
            "image_size": self.image_size,
            "segmentation_backend": self.segmentation_backend,
            "optical_flow": self.optical_flow.runtime_status(),
            "text_prompt_ranker_available": bool(getattr(self.text_prompt_ranker, "available", False)),
        }
        tracking_status = getattr(self.tracking_segmentor, "runtime_status", None)
        if callable(tracking_status):
            status["tracking_segmentor"] = tracking_status()
        if self.reid is not None:
            status["reid"] = self.reid.runtime_status(probe_clip=probe_reid)
        else:
            status["reid"] = None
        return status

    def prepare_first_frame(self, frame):
        """Warm optional first-frame runtimes while the user selects the target."""
        prepare_frame = getattr(self.tracking_segmentor, "prepare_frame", None)
        if callable(prepare_frame):
            prepare_frame(frame)
        prepare_reid = getattr(self.reid, "prepare", None)
        if callable(prepare_reid):
            prepare_reid()

    def _embedding_debug_summary(self, embedding):
        """Return a compact summary of which embedding components are present."""
        if embedding is None:
            return {
                "appearance_present": False,
                "clip_present": False,
                "color_present": False,
            }
        return {
            "appearance_present": embedding.get("appearance") is not None,
            "clip_present": embedding.get("clip") is not None,
            "color_present": embedding.get("color") is not None,
        }

    def _prepare_tracking_frame(self, frame, frame_transform=None):
        frame = resize_frame(frame, max_dim=self.image_size)
        if frame_transform is not None:
            frame = frame_transform(frame)
        return frame

    def _read_initial_source_frame(self, video_path, frame_transform=None):
        """Read the initialization frame using latest-frame semantics for live inputs."""
        resolved_source, _tracker_source = resolve_video_source(video_path)
        if self.live_drop_stale_frames and is_live_video_source(resolved_source):
            reader = LatestFrameReader(video_path)
            try:
                ok, frame = reader.read()
                fps = reader.capture.get(5)
                source = reader.source
            finally:
                reader.release()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read first frame from '{source}'")
            return source, self._prepare_tracking_frame(frame, frame_transform=frame_transform), fps

        source, capture = open_video(video_path)
        try:
            ok, frame = capture.read()
            fps = capture.get(5)
        finally:
            capture.release()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read first frame from '{source}'")
        return source, self._prepare_tracking_frame(frame, frame_transform=frame_transform), fps

    def track(
        self,
        video_path,
        point=None,
        bbox=None,
        text_prompt=None,
        initial_frame=None,
        initial_fps=None,
        frame_transform=None,
    ):
        """Yield tracking results for each frame from a file, camera, or stream source."""
        prompt_count = sum(prompt is not None for prompt in (point, bbox, text_prompt))
        if prompt_count != 1:
            raise ValueError("Provide exactly one of point, bbox, or text_prompt.")
        prompt_mode = "point" if point is not None else ("bbox" if bbox is not None else "text")

        if initial_frame is None:
            source, first_frame, fps = self._read_initial_source_frame(video_path, frame_transform=frame_transform)
        else:
            source, _tracker_source = resolve_video_source(video_path)
            first_frame = self._prepare_tracking_frame(initial_frame, frame_transform=None)
            fps = initial_fps

        current_mask = self._initialize_mask(first_frame, point=point, bbox=bbox, text_prompt=text_prompt)
        if current_mask is None:
            raise RuntimeError("Failed to initialize a mask from the provided prompt.")

        current_bbox = mask_to_bbox(current_mask)
        if current_bbox is None:
            raise RuntimeError("Failed to derive an initial bounding box from the mask.")

        self.optical_flow.reset()

        if self.optical_flow.tracking_only:
            yield from self._track_optical_flow_only(
                video_path,
                source,
                first_frame,
                current_mask,
                current_bbox,
                prompt_mode,
                fps,
                frame_transform=frame_transform,
            )
            return

        if self.disable_reid:
            yield from self._track_disable_reid_strict(
                video_path,
                source,
                first_frame,
                current_mask,
                current_bbox,
                fps,
                frame_transform=frame_transform,
            )
            return

        semantic_prompt = self._build_semantic_prompt(first_frame, current_mask, text_prompt)
        current_embedding = self.reid.encode_mask(first_frame, current_mask)
        if current_embedding is None:
            raise RuntimeError("Failed to compute the initial appearance embedding for the selected object.")
        initial_embedding = current_embedding
        embedding_memory = [current_embedding]
        semantic_memory = self._initialize_semantic_memory(first_frame, current_mask, text_prompt)
        initial_area_reference = max(1.0, float(bbox_area(current_bbox)))
        recent_area_reference = max(1.0, float(bbox_area(current_bbox)))
        tracking_point = list(point) if point is not None else self._mask_anchor_point(current_mask, current_bbox)
        self._local_track_id = None
        self._local_track_ready = False

        yield from self._track_reid_with_strict_local(
            video_path=video_path,
            source=source,
            first_frame=first_frame,
            initial_mask=current_mask,
            initial_bbox=current_bbox,
            current_embedding=current_embedding,
            initial_embedding=initial_embedding,
            embedding_memory=embedding_memory,
            semantic_memory=semantic_memory,
            semantic_prompt=semantic_prompt,
            initial_area_reference=initial_area_reference,
            recent_area_reference=recent_area_reference,
            prompt_mode=prompt_mode,
            tracking_point=tracking_point,
            text_prompt=text_prompt,
            fps=fps,
            frame_transform=frame_transform,
        )

    def _iter_tracking_results(self, video_path, frame_transform=None):
        """Yield FastSAM tracking results directly from the source stream."""
        resolved_source, tracker_source = resolve_video_source(video_path)
        if self.live_drop_stale_frames and is_live_video_source(resolved_source):
            yield from self._iter_live_fastsam_tracking_results(tracker_source, frame_transform=frame_transform)
            return

        if frame_transform is not None:
            source, capture = open_video(tracker_source)
            try:
                capture.read()
                while True:
                    ok, frame = read_capture_frame(
                        capture,
                        drop_stale=False,
                        max_grab_frames=self.live_max_grab_frames,
                    )
                    if not ok or frame is None:
                        break
                    frame = self._prepare_tracking_frame(frame, frame_transform=frame_transform)
                    results = self.tracking_segmentor._run_track_model(
                        frame,
                        persist=True,
                        conf=self.local_tracking["track_confidence"],
                    )
                    for result in results:
                        if getattr(result, "orig_img", None) is not None:
                            result.orig_img = self._prepare_tracking_frame(result.orig_img, frame_transform=None)
                        yield result
            finally:
                capture.release()
            return

        stream = self.tracking_segmentor._run_track_source(
            tracker_source,
            stream=True,
            persist=False,
            conf=self.local_tracking["track_confidence"],
        )
        try:
            for result in stream:
                if getattr(result, "orig_img", None) is not None:
                    result.orig_img = self._prepare_tracking_frame(result.orig_img, frame_transform=None)
                yield result
        finally:
            close_stream = getattr(stream, "close", None)
            if callable(close_stream):
                close_stream()

    def _iter_live_fastsam_tracking_results(self, tracker_source, frame_transform=None):
        """Run FastSAM tracking from an OpenCV live source so stale frames can be dropped."""
        reader = LatestFrameReader(tracker_source)
        try:
            while True:
                ok, frame = reader.read()
                if not ok or frame is None:
                    break
                frame = self._prepare_tracking_frame(frame, frame_transform=frame_transform)
                results = self.tracking_segmentor._run_track_model(
                    frame,
                    persist=True,
                    conf=self.local_tracking["track_confidence"],
                )
                for result in results:
                    if getattr(result, "orig_img", None) is not None:
                        result.orig_img = self._prepare_tracking_frame(result.orig_img, frame_transform=None)
                    yield result
        finally:
            reader.release()

    def _iter_local_tracking_candidates(self, video_path, initial_frame, initial_mask, frame_transform=None):
        """Yield frame/candidate pairs from the configured local tracking backend."""
        if self.segmentation_backend == "fastsam":
            for result in self._iter_tracking_results(video_path, frame_transform=frame_transform):
                yield result.orig_img, self._extract_tracked_mask_candidates(result)
            return

        self.tracking_segmentor.reset(initial_frame, initial_mask)
        _resolved_source, tracker_source = resolve_video_source(video_path)
        if self.live_drop_stale_frames and is_live_video_source(_resolved_source):
            reader = LatestFrameReader(tracker_source)
            try:
                while True:
                    ok, frame = reader.read()
                    if not ok or frame is None:
                        break
                    frame = self._prepare_tracking_frame(frame, frame_transform=frame_transform)
                    yield frame, self.tracking_segmentor.track(frame)
            finally:
                reader.release()
            return

        source, capture = open_video(tracker_source)
        try:
            capture.read()
            while True:
                ok, frame = read_capture_frame(
                    capture,
                    drop_stale=False,
                    max_grab_frames=self.live_max_grab_frames,
                )
                if not ok or frame is None:
                    break
                frame = self._prepare_tracking_frame(frame, frame_transform=frame_transform)
                yield frame, self.tracking_segmentor.track(frame)
        finally:
            capture.release()

    def _iter_raw_frames_after_initial(self, video_path, frame_transform=None):
        """Yield resized raw frames without running the local segmentation tracker."""
        resolved_source, capture_source = resolve_video_source(video_path)
        if self.live_drop_stale_frames and is_live_video_source(resolved_source):
            reader = LatestFrameReader(capture_source)
            try:
                while True:
                    ok, frame = reader.read()
                    if not ok or frame is None:
                        break
                    yield self._prepare_tracking_frame(frame, frame_transform=frame_transform)
            finally:
                reader.release()
            return

        _source, capture = open_video(capture_source)
        try:
            capture.read()
            while True:
                ok, frame = read_capture_frame(
                    capture,
                    drop_stale=False,
                    max_grab_frames=self.live_max_grab_frames,
                )
                if not ok or frame is None:
                    break
                yield self._prepare_tracking_frame(frame, frame_transform=frame_transform)
        finally:
            capture.release()

    def _track_optical_flow_only(
        self,
        video_path,
        source,
        first_frame,
        initial_mask,
        initial_bbox,
        prompt_mode,
        fps,
        frame_transform=None,
    ):
        """Propagate the initialized mask with sparse optical flow only."""
        initialized = self.optical_flow.initialize_tracking(first_frame, initial_mask)
        yield {
            "frame_index": 1,
            "frame": first_frame,
            "mask": initial_mask,
            "bbox": initial_bbox,
            "center": self._bbox_center(initial_bbox),
            "missed_frames": 0,
            "reid_score": 1.0,
            "recovery_mode": "optical-flow-init" if initialized else "optical-flow-unavailable",
            "fps": fps,
            "source": self._source_payload(source),
            "debug": self._build_live_decision(
                result="optical-flow-init" if initialized else "optical-flow-unavailable",
                optical_flow=self.optical_flow.runtime_status(),
            )
            if self.debug
            else None,
        }
        if not initialized:
            return

        current_mask = initial_mask
        current_bbox = initial_bbox
        missed_frames = 0
        reid_missed_frames = 0
        frame_index = 1
        last_refresh_frame = -10_000_000
        initial_embedding = None
        initial_area_reference = max(1.0, float(bbox_area(initial_bbox)))
        scale_reference_bbox = initial_bbox

        for frame in self._iter_raw_frames_after_initial(video_path, frame_transform=frame_transform):
            frame_index += 1
            result = self.optical_flow.track_mask(frame)
            flow_rejected_reason = None
            if result is None:
                flow_rejected_reason = "no-result"

            if flow_rejected_reason is not None:
                missed_frames += 1
                reid_missed_frames += 1
                recovered = None
                if self._should_run_optical_flow_reid_recovery(reid_missed_frames):
                    recovered, initial_embedding = self._try_optical_flow_reid_recovery(
                        frame,
                        first_frame,
                        initial_mask,
                        initial_bbox,
                        initial_embedding,
                        current_mask,
                        current_bbox,
                        initial_area_reference,
                        prompt_mode,
                    )
                if recovered is not None:
                    current_mask = recovered["mask"]
                    current_bbox = recovered["bbox"]
                    missed_frames = 0
                    reid_missed_frames = 0
                    self.optical_flow.initialize_tracking(frame, current_mask)
                    yield {
                        "frame_index": frame_index,
                        "frame": frame,
                        "mask": current_mask,
                        "bbox": current_bbox,
                        "center": self._bbox_center(current_bbox),
                        "missed_frames": 0,
                        "reid_score": recovered["score"],
                        "recovery_mode": "reid-recovered",
                        "fps": fps,
                        "source": self._source_payload(source),
                        "debug": recovered["debug"] if self.debug else None,
                    }
                    continue
                if missed_frames > self.max_missed_frames:
                    break
                yield {
                    "frame_index": frame_index,
                    "frame": frame,
                    "mask": current_mask,
                    "bbox": current_bbox,
                    "center": self._bbox_center(current_bbox),
                    "missed_frames": missed_frames,
                    "reid_score": 0.0,
                    "recovery_mode": "optical-flow-stale",
                    "fps": fps,
                    "source": self._source_payload(source),
                    "debug": self._build_live_decision(
                        result="optical-flow-stale",
                        optical_flow_rejected=flow_rejected_reason,
                        missed_frames=missed_frames,
                        reid_missed_frames=reid_missed_frames,
                        reid_recovery_ready=self._should_run_optical_flow_reid_recovery(reid_missed_frames),
                    )
                    if self.debug
                    else None,
                }
                self.optical_flow.reset()
                continue

            proposed_mask = result.mask
            proposed_bbox = clamp_bbox(result.bbox, frame.shape)
            sanity_debug = None
            refresh_reason = self._optical_flow_segmentation_refresh_reason(
                result,
                proposed_bbox,
                current_mask,
                current_bbox,
                scale_reference_bbox,
            )
            if self._should_run_optical_flow_segmentation_check(
                frame_index,
                result.confidence,
                last_refresh_frame,
                refresh_reason,
            ):
                checked_mask, checked_bbox, sanity_debug = self._check_optical_flow_mask_with_segmentation(
                    frame,
                    proposed_mask,
                    proposed_bbox,
                    current_mask,
                    current_bbox,
                    refresh_reason,
                )
                last_refresh_frame = frame_index
                if checked_mask is not None and checked_bbox is not None:
                    current_mask = checked_mask
                    current_bbox = checked_bbox
                    scale_reference_bbox = checked_bbox
                    reid_missed_frames = 0
                    self.optical_flow.initialize_tracking(frame, current_mask)
                elif refresh_reason is not None:
                    missed_frames += 1
                    reid_missed_frames = 0
                    if bool(getattr(self.optical_flow, "reset_on_rejected_segmentation_refresh", True)) and (
                        not self._rejected_optical_flow_refresh_should_hold(refresh_reason)
                    ):
                        self.optical_flow.reset()
                    else:
                        self.optical_flow.initialize_tracking(frame, current_mask)
                    yield {
                        "frame_index": frame_index,
                        "frame": frame,
                        "mask": current_mask,
                        "bbox": current_bbox,
                        "center": self._bbox_center(current_bbox),
                        "missed_frames": missed_frames,
                        "reid_score": 0.0,
                        "recovery_mode": "optical-flow-segmentation-refresh-rejected",
                        "fps": fps,
                        "source": self._source_payload(source),
                        "debug": self._build_live_decision(
                            result="optical-flow-segmentation-refresh-rejected",
                            optical_flow=result.as_debug(),
                            segmentation_refresh_reason=refresh_reason,
                            segmentation_check=sanity_debug,
                            reid_missed_frames=reid_missed_frames,
                        )
                        if self.debug
                        else None,
                    }
                    continue
                else:
                    current_mask = proposed_mask
                    current_bbox = proposed_bbox
            else:
                current_mask = proposed_mask
                current_bbox = proposed_bbox
            missed_frames = 0
            reid_missed_frames = 0
            yield {
                "frame_index": frame_index,
                "frame": frame,
                "mask": current_mask,
                "bbox": current_bbox,
                "center": self._bbox_center(current_bbox),
                "missed_frames": 0,
                "reid_score": result.confidence,
                "recovery_mode": "optical-flow",
                "fps": fps,
                "source": self._source_payload(source),
                "debug": self._build_live_decision(
                    result="optical-flow",
                    optical_flow=result.as_debug(),
                    segmentation_refresh_reason=refresh_reason,
                    segmentation_check=sanity_debug,
                )
                if self.debug
                else None,
            }

    def _should_run_optical_flow_segmentation_check(
        self,
        frame_index,
        flow_confidence=None,
        last_refresh_frame=None,
        refresh_reason=None,
    ):
        if refresh_reason is not None:
            return True
        interval = int(getattr(self.optical_flow, "segmentation_check_interval", 0))
        if interval > 0 and frame_index > 1 and (frame_index % interval) == 0:
            return True
        if not bool(getattr(self.optical_flow, "refresh_on_low_confidence", False)):
            return False
        if flow_confidence is None:
            return False
        threshold = float(getattr(self.optical_flow, "refresh_confidence_threshold", 0.6))
        if float(flow_confidence) >= threshold:
            return False
        cooldown = int(getattr(self.optical_flow, "refresh_cooldown_frames", 10))
        if last_refresh_frame is not None and (frame_index - int(last_refresh_frame)) < cooldown:
            return False
        return True

    def _optical_flow_segmentation_refresh_reason(
        self,
        result,
        bbox,
        trusted_mask=None,
        trusted_bbox=None,
        scale_reference_bbox=None,
    ):
        if result is None:
            return None
        if result.confidence < self.optical_flow.min_confidence:
            return "low-confidence"
        mask = result.mask
        if mask is None or bbox is None:
            return "missing-area"
        if bool(getattr(self.optical_flow, "refresh_on_scale_change", True)) and scale_reference_bbox is not None:
            scale_ratio = float(bbox_area(bbox)) / max(1.0, float(bbox_area(scale_reference_bbox)))
            if (
                scale_ratio < float(getattr(self.optical_flow, "scale_change_min_ratio", 0.55))
                or scale_ratio > float(getattr(self.optical_flow, "scale_change_max_ratio", 1.8))
            ):
                return "scale-change"
        if (
            bool(getattr(self.optical_flow, "refresh_on_trusted_overlap_drop", True))
            and trusted_mask is not None
            and trusted_bbox is not None
        ):
            trusted_mask_overlap = mask_iou(mask, trusted_mask)
            trusted_bbox_overlap = bbox_iou(bbox, trusted_bbox)
            if (
                trusted_mask_overlap < float(getattr(self.optical_flow, "trusted_overlap_min_mask_iou", 0.02))
                and trusted_bbox_overlap < float(getattr(self.optical_flow, "trusted_overlap_min_bbox_iou", 0.05))
            ):
                return "trusted-overlap-drop"
        return None

    def _should_run_optical_flow_reid_recovery(self, missed_frames):
        if self.disable_reid or self.reid is None:
            return False
        if missed_frames < self.global_recovery_min_stale:
            return False
        return (missed_frames - self.global_recovery_min_stale) % self.global_recovery_stride == 0

    @staticmethod
    def _rejected_optical_flow_refresh_should_hold(refresh_reason):
        return refresh_reason in {"scale-change", "trusted-overlap-drop", "low-confidence"}

    def _try_optical_flow_reid_recovery(
        self,
        frame,
        first_frame,
        initial_mask,
        initial_bbox,
        initial_embedding,
        current_mask,
        current_bbox,
        initial_area_reference,
        prompt_mode,
    ):
        if initial_embedding is None:
            initial_embedding = self.reid.encode_mask(first_frame, initial_mask)
            if initial_embedding is None:
                return None, initial_embedding

        raw_global_masks = self._segment_everything(frame)
        global_masks = self._build_global_recovery_candidates(raw_global_masks, current_bbox)
        global_mask, global_embedding, global_metrics = self._choose_best_mask(
            frame,
            global_masks,
            reference_embedding=initial_embedding,
            anchor_embedding=initial_embedding,
            memory_embeddings=[initial_embedding],
            semantic_memory=None,
            recent_area_reference=initial_area_reference,
            semantic_prompt=None,
            previous_mask=current_mask,
            previous_bbox=current_bbox,
            stable_local_frames=0,
            candidate_context="global",
        )
        global_debug = self._last_candidate_debug("global")
        if global_mask is None or not self._accept_global_recovery(
            frame,
            global_mask,
            global_metrics,
            current_mask,
            current_bbox,
            initial_area_reference,
            initial_area_reference,
            prompt_mode,
            None,
        ):
            debug = self._build_live_decision(result="reid-recovery-rejected")
            if self.debug:
                debug["global"] = global_debug
            return None, initial_embedding

        recovered_bbox = mask_to_bbox(global_mask)
        if recovered_bbox is None:
            return None, initial_embedding

        debug = self._build_live_decision(
            result="reid-recovered",
            reid_score=None if global_metrics is None else round(float(global_metrics.get("score", 0.0)), 4),
        )
        if self.debug:
            debug["global"] = global_debug
        return (
            {
                "mask": global_mask,
                "bbox": clamp_bbox(recovered_bbox, frame.shape),
                "embedding": global_embedding,
                "score": 0.0 if global_metrics is None else global_metrics.get("score", 0.0),
                "debug": debug,
            },
            initial_embedding,
        )

    def _check_optical_flow_mask_with_segmentation(
        self,
        frame,
        current_mask,
        current_bbox,
        trusted_mask=None,
        trusted_bbox=None,
        refresh_reason=None,
    ):
        prompt_bbox = expand_bbox(trusted_bbox if trusted_bbox is not None else current_bbox, frame.shape, self.bbox_margin)
        candidate_masks = []
        candidate_masks.extend(self._segment_everything_in_bbox(frame, prompt_bbox))
        bbox_masks = [] if self.bbox_segmentor is None else self.bbox_segmentor.segment(frame, prompt_bbox)
        if bbox_masks is not None:
            candidate_masks.extend(bbox_masks)
        if (
            (
                bool(getattr(self.optical_flow, "segmentation_check_search_proposed_bbox", False))
                or refresh_reason == "scale-change"
            )
            and trusted_bbox is not None
            and current_bbox is not None
            and (refresh_reason == "scale-change" or bbox_iou(trusted_bbox, current_bbox) < 0.2)
        ):
            proposed_prompt_bbox = expand_bbox(current_bbox, frame.shape, self.bbox_margin)
            candidate_masks.extend(self._segment_everything_in_bbox(frame, proposed_prompt_bbox))
            proposed_bbox_masks = [] if self.bbox_segmentor is None else self.bbox_segmentor.segment(frame, proposed_prompt_bbox)
            if proposed_bbox_masks is not None:
                candidate_masks.extend(proposed_bbox_masks)
        candidate_masks = self._unique_masks_by_bbox(candidate_masks)
        best_mask = None
        best_bbox = None
        best_score = None
        best_mask_iou = 0.0
        best_bbox_iou = 0.0
        best_trusted_mask_iou = 0.0
        best_trusted_bbox_iou = 0.0
        best_trusted_mask_coverage = 0.0
        best_frame_area_ratio = 0.0
        best_frame_bbox_ratio = 0.0
        for candidate_mask in candidate_masks:
            candidate_bbox = mask_to_bbox(candidate_mask)
            if candidate_bbox is None:
                continue
            candidate_mask_iou = mask_iou(candidate_mask, current_mask)
            candidate_bbox_iou = bbox_iou(candidate_bbox, current_bbox)
            candidate_trusted_mask_iou = 0.0 if trusted_mask is None else mask_iou(candidate_mask, trusted_mask)
            candidate_trusted_bbox_iou = 0.0 if trusted_bbox is None else bbox_iou(candidate_bbox, trusted_bbox)
            candidate_trusted_mask_coverage = (
                0.0 if trusted_mask is None else self._mask_coverage(candidate_mask, trusted_mask)
            )
            frame_area = max(1.0, float(frame.shape[0] * frame.shape[1]))
            candidate_frame_area_ratio = float(np.count_nonzero(candidate_mask)) / frame_area
            candidate_frame_bbox_ratio = float(bbox_area(candidate_bbox)) / frame_area
            if trusted_mask is None or trusted_bbox is None:
                score = (0.6 * candidate_mask_iou) + (0.4 * candidate_bbox_iou)
            else:
                score = (
                    0.45 * candidate_trusted_bbox_iou
                    + 0.35 * candidate_trusted_mask_iou
                    + 0.12 * candidate_bbox_iou
                    + 0.08 * candidate_mask_iou
                )
            if best_score is None or score > best_score:
                best_mask = candidate_mask
                best_bbox = clamp_bbox(candidate_bbox, frame.shape)
                best_score = score
                best_mask_iou = candidate_mask_iou
                best_bbox_iou = candidate_bbox_iou
                best_trusted_mask_iou = candidate_trusted_mask_iou
                best_trusted_bbox_iou = candidate_trusted_bbox_iou
                best_trusted_mask_coverage = candidate_trusted_mask_coverage
                best_frame_area_ratio = candidate_frame_area_ratio
                best_frame_bbox_ratio = candidate_frame_bbox_ratio

        if trusted_mask is None or trusted_bbox is None:
            accepted = (
                best_mask is not None
                and best_mask_iou >= self.optical_flow.segmentation_check_min_mask_iou
                and best_bbox_iou >= self.optical_flow.segmentation_check_min_bbox_iou
            )
        else:
            accepted = best_mask is not None and (
                best_trusted_mask_iou >= self.optical_flow.segmentation_check_min_trusted_mask_iou
                or best_trusted_bbox_iou >= self.optical_flow.segmentation_check_min_trusted_bbox_iou
            )
            forced_reasons = {
                "trusted-overlap-drop",
                "area-expand",
                "area-collapse",
                "low-confidence",
                "missing-area",
            }
            if refresh_reason in forced_reasons:
                accepted = accepted and (
                    best_trusted_mask_coverage
                    >= float(getattr(self.optical_flow, "forced_refresh_min_trusted_coverage", 0.55))
                ) and (
                    best_trusted_mask_iou >= float(getattr(self.optical_flow, "forced_refresh_min_trusted_mask_iou", 0.12))
                    or best_trusted_bbox_iou >= float(getattr(self.optical_flow, "forced_refresh_min_trusted_bbox_iou", 0.22))
                )
            large_ratio = float(getattr(self.optical_flow, "segmentation_check_large_candidate_frame_ratio", 0.55))
            if large_ratio > 0.0 and (
                best_frame_area_ratio >= large_ratio or best_frame_bbox_ratio >= large_ratio
            ):
                accepted = accepted and (
                    best_trusted_mask_coverage
                    >= float(getattr(self.optical_flow, "segmentation_check_large_candidate_min_trusted_coverage", 0.35))
                )
        debug = {
            "candidates": len(candidate_masks),
            "accepted": bool(accepted),
            "score": None if best_score is None else round(float(best_score), 4),
            "mask_iou": round(float(best_mask_iou), 4),
            "bbox_iou": round(float(best_bbox_iou), 4),
            "trusted_mask_iou": round(float(best_trusted_mask_iou), 4),
            "trusted_bbox_iou": round(float(best_trusted_bbox_iou), 4),
            "trusted_mask_coverage": round(float(best_trusted_mask_coverage), 4),
            "frame_area_ratio": round(float(best_frame_area_ratio), 4),
            "frame_bbox_ratio": round(float(best_frame_bbox_ratio), 4),
            "refresh_reason": refresh_reason,
            "bbox": best_bbox,
        }
        if not accepted:
            return None, None, debug
        return best_mask, best_bbox, debug

    def _track_disable_reid_strict(
        self,
        video_path,
        source,
        first_frame,
        initial_mask,
        initial_bbox,
        fps,
        frame_transform=None,
    ):
        """Run strict Ultralytics FastSAM tracking with no custom recovery logic."""
        yield {
            "frame_index": 1,
            "frame": first_frame,
            "mask": initial_mask,
            "bbox": initial_bbox,
            "missed_frames": 0,
            "reid_score": 1.0,
            "recovery_mode": "init",
            "fps": fps,
            "source": self._source_payload(source),
            "debug": None,
        }
        self.optical_flow.reset()

        selected_track_id = None
        frame_index = 1

        for frame, candidates in self._iter_local_tracking_candidates(
            video_path,
            first_frame,
            initial_mask,
            frame_transform=frame_transform,
        ):
            if not candidates:
                break

            if selected_track_id is None:
                best = None
                best_score = None
                for track_id, mask in candidates:
                    if track_id is None:
                        continue
                    candidate_bbox = mask_to_bbox(mask)
                    if candidate_bbox is None:
                        continue
                    score = (
                        self.local_tracking["init_match"]["mask_weight"] * mask_iou(mask, initial_mask)
                    ) + (
                        self.local_tracking["init_match"]["bbox_weight"] * bbox_iou(candidate_bbox, initial_bbox)
                    )
                    if best_score is None or score > best_score:
                        best = (track_id, mask, candidate_bbox)
                        best_score = score
                if best is None:
                    break
                selected_track_id, matched_mask, matched_bbox = best
            else:
                matched_mask = None
                matched_bbox = None
                for track_id, mask in candidates:
                    if track_id != selected_track_id:
                        continue
                    matched_mask = mask
                    matched_bbox = mask_to_bbox(mask)
                    break
                if matched_mask is None or matched_bbox is None:
                    break

            frame_index += 1
            accepted_bbox = clamp_bbox(matched_bbox, frame.shape)
            yield {
                "frame_index": frame_index,
                "frame": frame,
                "mask": matched_mask,
                "bbox": accepted_bbox,
                "missed_frames": 0,
                "reid_score": 1.0,
                "recovery_mode": "local",
                "fps": fps,
                "source": self._source_payload(source),
                "debug": None,
            }

    def _track_reid_with_strict_local(
        self,
        video_path,
        source,
        first_frame,
        initial_mask,
        initial_bbox,
        current_embedding,
        initial_embedding,
        embedding_memory,
        semantic_memory,
        semantic_prompt,
        initial_area_reference,
        recent_area_reference,
        prompt_mode,
        tracking_point,
        text_prompt,
        fps,
        frame_transform=None,
    ):
        """Let FastSAM own local tracking and only use ReID after FastSAM loses the track."""
        init_debug = None
        init_debug = self._build_live_decision(result="init", selected_track_id=None)
        if self.debug:
            init_debug["runtime_status"] = self.runtime_status(probe_reid=False)
            init_debug["initial_embedding"] = self._embedding_debug_summary(current_embedding)
        yield {
            "frame_index": 1,
            "frame": first_frame,
            "mask": initial_mask,
            "bbox": initial_bbox,
            "missed_frames": 0,
            "reid_score": 1.0,
            "recovery_mode": "init",
            "fps": fps,
            "source": self._source_payload(source),
            "debug": init_debug,
        }

        current_mask = initial_mask
        current_bbox = initial_bbox
        frame_index = 1
        selected_track_id = None
        stable_local_frames = 0
        missed_frames = 0
        stale_started_at = None
        self._last_debug = None

        def recover_from_masks(frame, recovery_masks, local_debug=None):
            nonlocal current_mask, current_bbox, current_embedding, embedding_memory
            nonlocal semantic_memory, semantic_prompt, recent_area_reference, tracking_point
            nonlocal stable_local_frames, selected_track_id, frame_index

            if recovery_masks is None or len(recovery_masks) == 0:
                return False

            global_mask, global_embedding, global_metrics = self._choose_best_mask(
                frame,
                recovery_masks,
                reference_embedding=current_embedding,
                anchor_embedding=initial_embedding,
                memory_embeddings=embedding_memory,
                semantic_memory=semantic_memory,
                recent_area_reference=recent_area_reference,
                semantic_prompt=semantic_prompt,
                previous_mask=current_mask,
                previous_bbox=current_bbox,
                stable_local_frames=stable_local_frames,
                candidate_context="global",
            )
            global_debug = self._last_candidate_debug("global")
            if global_mask is None or not self._accept_global_recovery(
                frame,
                global_mask,
                global_metrics,
                current_mask,
                current_bbox,
                initial_area_reference,
                recent_area_reference,
                prompt_mode,
                None,
            ):
                return False

            matched_bbox = mask_to_bbox(global_mask)
            if matched_bbox is None:
                return False

            frame_index += 1
            current_mask = global_mask
            current_bbox = clamp_bbox(matched_bbox, frame.shape)
            update_local_reference = getattr(self.tracking_segmentor, "update_reference", None)
            if callable(update_local_reference):
                update_local_reference(frame, current_mask)
            if global_embedding is not None:
                live_update_rate = self._reference_update_rate(global_metrics, "global-confirmed", anchor=False)
                if live_update_rate > 0.0:
                    current_embedding = self.reid.update_reference(
                        current_embedding, global_embedding, update_rate=live_update_rate
                    )
                if self._should_store_memory(global_metrics, "global-confirmed"):
                    embedding_memory = self._append_memory_embedding(embedding_memory, global_embedding)
                    semantic_entry = self._build_semantic_memory_entry(frame, current_mask)
                    semantic_memory = self._append_semantic_memory(semantic_memory, semantic_entry)

            recent_area_reference = self._update_area_reference(recent_area_reference, current_bbox)
            stable_local_frames = 0
            selected_track_id = None
            tracking_point = self._mask_anchor_point(current_mask, current_bbox)
            if text_prompt:
                refreshed_prompt = self._build_semantic_prompt(frame, current_mask, text_prompt)
                if refreshed_prompt:
                    semantic_prompt = refreshed_prompt

            debug_payload = self._build_live_decision(
                result="global-confirmed",
                local_score=None,
                local_plausible=None,
                local_threshold=None,
                selected_track_id=selected_track_id,
            )
            if self.debug:
                debug_payload["local"] = local_debug
                debug_payload["global"] = global_debug

            yield_payload = {
                "frame_index": frame_index,
                "frame": frame,
                "mask": current_mask,
                "bbox": current_bbox,
                "missed_frames": 0,
                "reid_score": 0.0 if global_metrics is None else global_metrics.get("score", 0.0),
                "recovery_mode": "global-confirmed",
                "fps": fps,
                "source": self._source_payload(source),
                "debug": debug_payload,
            }
            return yield_payload

        def stale_payload(frame, local_debug=None):
            nonlocal frame_index, stable_local_frames, selected_track_id, missed_frames, stale_started_at

            frame_index += 1
            stable_local_frames = 0
            selected_track_id = None
            missed_frames += 1
            if stale_started_at is None:
                stale_started_at = time.perf_counter()

            debug_payload = self._build_live_decision(
                result="stale",
                local_score=None,
                local_plausible=False,
                local_threshold=None,
                selected_track_id=selected_track_id,
            )
            if self.debug:
                debug_payload["local"] = local_debug
                debug_payload["global"] = self._last_candidate_debug("global")

            return {
                "frame_index": frame_index,
                "frame": frame,
                "mask": current_mask,
                "bbox": current_bbox,
                "missed_frames": missed_frames,
                "reid_score": 0.0,
                "recovery_mode": "stale",
                "fps": fps,
                "source": self._source_payload(source),
                "debug": debug_payload,
            }

        def stale_timed_out():
            if self.max_missed_seconds is not None and stale_started_at is not None:
                if (time.perf_counter() - stale_started_at) >= self.max_missed_seconds:
                    return True
            return missed_frames >= self.max_missed_frames

        def choose_local_reid_candidate(frame, candidates):
            """Only spend ReID on alternate local tracks when continuity has already degraded."""
            candidate_masks = [mask for _track_id, mask in candidates]
            best_mask, best_embedding, best_metrics = self._choose_best_mask(
                frame,
                candidate_masks,
                reference_embedding=current_embedding,
                anchor_embedding=initial_embedding,
                memory_embeddings=embedding_memory,
                semantic_memory=semantic_memory,
                recent_area_reference=recent_area_reference,
                semantic_prompt=semantic_prompt,
                previous_mask=current_mask,
                previous_bbox=current_bbox,
                stable_local_frames=stable_local_frames,
                candidate_context="local",
            )
            if best_mask is None or best_metrics is None:
                return None, None, None

            threshold = self._local_threshold(best_mask, current_mask, current_bbox, best_metrics)
            plausible = self._accept_simple_local(
                best_mask,
                current_mask,
                current_bbox,
            )
            return (
                {
                    "track_id": self._track_id_for_mask(candidates, best_mask, best_metrics.get("candidate_bbox")),
                    "mask": best_mask,
                    "bbox": best_metrics.get("candidate_bbox"),
                    "embedding": best_embedding,
                    "metrics": best_metrics,
                },
                threshold,
                plausible,
            )

        for frame, candidates in self._iter_local_tracking_candidates(
            video_path,
            first_frame,
            initial_mask,
            frame_transform=frame_transform,
        ):
            local_debug = None
            if candidates:
                candidate_masks = [mask for _track_id, mask in candidates]
                self._choose_best_mask_spatial_only(
                    candidate_masks,
                    recent_area_reference=recent_area_reference,
                    previous_mask=current_mask,
                    previous_bbox=current_bbox,
                    candidate_context="local",
                )
                local_debug = self._last_candidate_debug("local")

            if missed_frames > 0:
                recovery_masks = self._segment_everything(frame)
                recovered = recover_from_masks(frame, recovery_masks, local_debug=local_debug)
                if recovered:
                    yield recovered
                    missed_frames = 0
                    stale_started_at = None
                    continue
                payload = stale_payload(frame, local_debug=local_debug)
                yield payload
                if stale_timed_out():
                    break
                continue

            if not candidates:
                recovery_masks = self._segment_everything(frame)
                recovered = recover_from_masks(frame, recovery_masks, local_debug=local_debug)
                if not recovered:
                    payload = stale_payload(frame)
                    yield payload
                    if stale_timed_out():
                        break
                    continue
                yield recovered
                missed_frames = 0
                stale_started_at = None
                continue

            recovery_mode = "local"
            recovery_score = 1.0
            next_metrics = {"score": 1.0}
            next_embedding = None
            global_debug = None
            local_target_plausible = None
            local_threshold = None

            if selected_track_id is None:
                best = None
                best_score = None
                for track_id, mask in candidates:
                    if track_id is None:
                        continue
                    candidate_bbox = mask_to_bbox(mask)
                    if candidate_bbox is None:
                        continue
                    score = (
                        self.local_tracking["init_match"]["mask_weight"] * mask_iou(mask, initial_mask)
                    ) + (
                        self.local_tracking["init_match"]["bbox_weight"] * bbox_iou(candidate_bbox, initial_bbox)
                    )
                    if best_score is None or score > best_score:
                        best = (track_id, mask, candidate_bbox)
                        best_score = score
                if best is None:
                    recovery_masks = self._segment_everything(frame)
                    recovered = recover_from_masks(frame, recovery_masks, local_debug=local_debug)
                    if not recovered:
                        payload = stale_payload(frame, local_debug=local_debug)
                        yield payload
                        if stale_timed_out():
                            break
                        continue
                    yield recovered
                    missed_frames = 0
                    stale_started_at = None
                    continue
                selected_track_id, matched_mask, matched_bbox = best
                next_embedding = self.reid.encode_mask(frame, matched_mask)
                local_target_plausible = True
                local_threshold = 0.0
            else:
                matched_track = self._candidate_for_track_id(candidates, selected_track_id)
                matched_mask = None if matched_track is None else matched_track[1]
                matched_bbox = None if matched_track is None else mask_to_bbox(matched_track[1])

                if matched_mask is None or matched_bbox is None:
                    recovery_masks = self._segment_everything(frame)
                    recovered = recover_from_masks(frame, recovery_masks, local_debug=local_debug)
                    if not recovered:
                        payload = stale_payload(frame, local_debug=local_debug)
                        yield payload
                        if stale_timed_out():
                            break
                        continue
                    yield recovered
                    missed_frames = 0
                    stale_started_at = None
                    continue

                continuity = self._local_track_continuity(
                    matched_mask,
                    current_mask,
                    current_bbox,
                    recent_area_reference=recent_area_reference,
                )
                current_track_untrusted = self._should_force_reid_from_local_track(
                    continuity,
                )
                local_plausibility_metrics = {
                    "score": continuity["continuity_score"],
                    "bbox_iou": continuity["bbox_iou"],
                    "mask_iou": continuity["mask_iou"],
                    "area_ratio": continuity["area_ratio"],
                    "distance": continuity["distance"],
                    "motion_ratio": continuity["motion_ratio"],
                }
                local_target_plausible = self._is_plausible_target_mask(
                    frame,
                    matched_mask,
                    local_plausibility_metrics,
                    current_bbox,
                    current_mask,
                    initial_area_reference,
                    recent_area_reference,
                    prompt_mode,
                    None,
                )
                current_track_untrusted = current_track_untrusted or (not local_target_plausible)
                if current_track_untrusted:
                    local_reid_choice, local_reid_threshold, local_reid_plausible = choose_local_reid_candidate(
                        frame, candidates
                    )
                    best_local_ready = (
                        local_reid_choice is not None
                        and local_reid_choice["track_id"] is not None
                        and local_reid_plausible
                        and (
                            local_reid_choice["metrics"].get("trusted_continuity_candidate", 0.0) >= 1.0
                            or local_reid_choice["metrics"].get("score", 0.0)
                            >= max(
                                (local_reid_threshold or 0.0) + self.local_switch_threshold_boost,
                                self.reid_threshold + self.local_switch_score_boost,
                            )
                        )
                    )
                    if local_reid_choice is None:
                        best_local_ready = False
                        local_switch_identity_gap = 1.0
                        local_switch_anchor = 0.0
                        local_switch_memory = 0.0
                        local_switch_clip = None
                        local_switch_score = 0.0
                        local_switch_trusted_continuity = False
                    else:
                        local_switch_identity_gap = local_reid_choice["metrics"].get("identity_gap", 1.0)
                        local_switch_anchor = local_reid_choice["metrics"].get("anchor_similarity", 0.0)
                        local_switch_memory = local_reid_choice["metrics"].get("memory_similarity", 0.0)
                        local_switch_clip = local_reid_choice["metrics"].get("clip_floor")
                        local_switch_score = local_reid_choice["metrics"].get("score", 0.0)
                        local_switch_trusted_continuity = (
                            local_reid_choice["metrics"].get("trusted_continuity_candidate", 0.0) >= 1.0
                        )
                    catastrophic_continuity_loss = (
                        continuity["continuity_score"] < self.local_switch_catastrophic_continuity
                    )
                    score_only_switch_ready = (
                        local_switch_score
                        >= (continuity["continuity_score"] + self.local_switch_no_continuity_score_margin)
                    )
                    should_switch_local_track = (
                        best_local_ready
                        and local_reid_choice["track_id"] != selected_track_id
                        and (
                            local_switch_trusted_continuity
                            or catastrophic_continuity_loss
                            or score_only_switch_ready
                        )
                        and local_switch_identity_gap <= self.local_switch_max_identity_gap
                        and local_switch_anchor >= max(
                            self.reid_threshold + self.local_switch_score_boost,
                            self.local_switch_min_anchor_similarity,
                        )
                        and local_switch_memory >= max(
                            self.reid_threshold - 0.02,
                            self.local_switch_min_memory_similarity,
                        )
                        and (local_switch_clip is None or local_switch_clip >= self.local_switch_min_clip_floor)
                        and (
                            continuity["continuity_score"] < self.local_switch_max_continuity
                            or local_switch_score
                            >= (continuity["continuity_score"] + self.local_switch_min_score_margin)
                        )
                    )
                    if should_switch_local_track:
                        matched_mask = local_reid_choice["mask"]
                        matched_bbox = local_reid_choice["bbox"]
                        selected_track_id = local_reid_choice["track_id"]
                        next_embedding = local_reid_choice["embedding"]
                        next_metrics = dict(local_reid_choice["metrics"])
                        recovery_score = next_metrics.get("score", 0.0)
                    else:
                        recovery_masks = self._segment_everything(frame)
                        recovered = recover_from_masks(frame, recovery_masks, local_debug=local_debug)
                        if not recovered:
                            payload = stale_payload(frame, local_debug=local_debug)
                            yield payload
                            if stale_timed_out():
                                break
                            continue
                        yield recovered
                        missed_frames = 0
                        stale_started_at = None
                        continue
                else:
                    next_embedding = self.reid.encode_mask(frame, matched_mask)
                    recovery_score = continuity["continuity_score"]
                    next_metrics = dict(local_plausibility_metrics)
                if matched_mask is not None and matched_bbox is not None:
                    local_threshold = self._local_threshold(matched_mask, current_mask, current_bbox, next_metrics)

            if matched_mask is None or matched_bbox is None:
                break

            frame_index += 1
            missed_frames = 0
            stale_started_at = None
            current_mask = matched_mask
            current_bbox = clamp_bbox(matched_bbox, frame.shape)
            update_local_reference = getattr(self.tracking_segmentor, "update_reference", None)
            if callable(update_local_reference):
                update_local_reference(frame, current_mask)
            if next_embedding is not None:
                live_update_rate = self._reference_update_rate(next_metrics, recovery_mode, anchor=False)
                if live_update_rate > 0.0:
                    current_embedding = self.reid.update_reference(
                        current_embedding, next_embedding, update_rate=live_update_rate
                    )
                if self._should_store_memory(next_metrics, recovery_mode):
                    embedding_memory = self._append_memory_embedding(embedding_memory, next_embedding)
                    semantic_entry = self._build_semantic_memory_entry(frame, current_mask)
                    semantic_memory = self._append_semantic_memory(semantic_memory, semantic_entry)
            if recovery_mode in {"local", "global-confirmed"}:
                recent_area_reference = self._update_area_reference(recent_area_reference, current_bbox)
            if recovery_mode == "local":
                stable_local_frames += 1
            else:
                stable_local_frames = 0
            tracking_point = self._mask_anchor_point(current_mask, current_bbox)
            if recovery_mode in {"local", "global-confirmed"} and text_prompt:
                refreshed_prompt = self._build_semantic_prompt(frame, current_mask, text_prompt)
                if refreshed_prompt:
                    semantic_prompt = refreshed_prompt

            debug_payload = self._build_live_decision(
                result=recovery_mode,
                local_score=recovery_score if recovery_mode == "local" else None,
                local_plausible=local_target_plausible if recovery_mode == "local" else None,
                local_threshold=None if local_threshold is None else round(float(local_threshold), 4),
                selected_track_id=selected_track_id,
                continuity_bbox_iou=None
                if matched_bbox is None
                else round(float(next_metrics.get("bbox_iou", 0.0)), 4),
                continuity_mask_iou=None
                if matched_bbox is None
                else round(float(next_metrics.get("mask_iou", 0.0)), 4),
                continuity_area_ratio=None
                if matched_bbox is None
                else round(float(next_metrics.get("area_ratio", 0.0)), 4),
                continuity_motion_ratio=None
                if matched_bbox is None
                else round(float(next_metrics.get("motion_ratio", 0.0)), 4),
                continuity_distance=None
                if matched_bbox is None
                else round(float(next_metrics.get("distance", 0.0)), 4),
            )
            if self.debug:
                debug_payload["local"] = local_debug
                debug_payload["global"] = global_debug

            yield {
                "frame_index": frame_index,
                "frame": frame,
                "mask": current_mask,
                "bbox": current_bbox,
                "missed_frames": 0,
                "reid_score": recovery_score,
                "recovery_mode": recovery_mode,
                "fps": fps,
                "source": self._source_payload(source),
                "debug": debug_payload,
            }

    def _initialize_mask(self, frame, point=None, bbox=None, text_prompt=None):
        """Create the first object mask from exactly one user-provided prompt type."""
        if point is not None:
            return self._initialize_point_mask(frame, point)
        if bbox is not None:
            return self._initialize_bbox_mask(frame, bbox)
        else:
            masks = []
            masks.extend(self.text_segmentor.segment(frame, text_prompt))
            masks.extend(self.everything_segmentor.segment(frame))
            masks = self._unique_masks_by_bbox(masks)
            if self.text_prompt_ranker is not None:
                masks = self.text_prompt_ranker.filter_scene_like_masks(frame, masks)
                masks = self.text_prompt_ranker.rerank_masks(
                    frame,
                    masks,
                    text_prompt,
                    score_all=True,
                    semantic_only=True,
                )
            masks = masks[:4]

        if len(masks) == 0:
            return None
        return masks[0]

    def _initialize_bbox_mask(self, frame, bbox):
        """Choose a fuller bbox-initialized mask instead of blindly taking the first prompt result."""
        candidate_masks = []
        candidate_masks.extend(self.bbox_segmentor.segment(frame, bbox))
        candidate_masks.extend(self._segment_everything_in_bbox(frame, bbox))
        candidate_masks = self._unique_masks_by_bbox(candidate_masks)
        if not candidate_masks:
            return None

        target_area = max(1.0, float(bbox_area(bbox)))
        best_mask = None
        best_score = None
        area_penalty_weight = self.local_tracking["bbox_init"]["area_penalty_weight"]
        for mask in candidate_masks:
            candidate_bbox = mask_to_bbox(mask)
            if candidate_bbox is None:
                continue
            overlap = bbox_iou(candidate_bbox, bbox)
            area_ratio = bbox_area(candidate_bbox) / target_area
            score = overlap - (area_penalty_weight * abs(area_ratio - 1.0))
            if best_score is None or score > best_score:
                best_mask = mask
                best_score = score
        return best_mask

    def _initialize_point_mask(self, frame, point):
        """Choose a fuller instance mask for a clicked point instead of a tiny part mask."""
        point_masks = self.point_segmentor.segment_candidates(frame, point)
        everything_masks = self.everything_segmentor.segment(frame)
        containing_masks = self._masks_containing_point(everything_masks, point)

        candidate_masks = []
        candidate_masks.extend(containing_masks[:8])
        candidate_masks.extend(point_masks[:4])
        if not candidate_masks:
            return None

        height, width = frame.shape[:2]
        frame_area = float(height * width)
        best_mask = None
        best_score = None
        point_init_cfg = self.local_tracking["point_init"]
        for index, mask in enumerate(candidate_masks):
            bbox = mask_to_bbox(mask)
            if bbox is None:
                continue
            area_ratio = bbox_area(bbox) / max(frame_area, 1.0)
            x1, y1, x2, y2 = bbox
            bbox_width = max(1.0, float(x2 - x1))
            bbox_height = max(1.0, float(y2 - y1))
            aspect_ratio = max(bbox_width / bbox_height, bbox_height / bbox_width)

            # Favor medium-sized, person/object-like full masks over tiny part masks
            # and over scene-sized blobs that happen to contain the click.
            size_score = -abs(area_ratio - point_init_cfg["target_area_ratio"])
            if area_ratio < point_init_cfg["tiny_area_cutoff"]:
                size_score -= point_init_cfg["tiny_area_penalty"]
            if area_ratio > point_init_cfg["large_area_cutoff"]:
                size_score -= point_init_cfg["large_area_penalty"]
            aspect_penalty = max(0.0, aspect_ratio - point_init_cfg["aspect_ratio_cutoff"]) * point_init_cfg[
                "aspect_penalty_weight"
            ]
            score = size_score - aspect_penalty - (point_init_cfg["order_penalty_weight"] * index)

            if best_score is None or score > best_score:
                best_mask = mask
                best_score = score
        return best_mask

    def _masks_containing_point(self, masks, point):
        """Return full-frame masks that contain the selected point."""
        if masks is None:
            return []
        x, y = int(point[0]), int(point[1])
        matched = []
        for mask in masks:
            if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]):
                continue
            if mask[y, x] > 0:
                matched.append(mask)
        return matched

    def _segment_everything_in_bbox(self, frame, bbox):
        """Run full-mask segmentation on a local crop and lift results back to full-frame masks."""
        x1, y1, x2, y2 = clamp_bbox(bbox, frame.shape)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        crop_masks = self.everything_segmentor.segment(crop)
        if crop_masks is None or len(crop_masks) == 0:
            return []

        full_masks = []
        for mask in crop_masks:
            canvas = frame[:, :, 0] * 0
            canvas = canvas.astype(mask.dtype)
            canvas[y1:y2, x1:x2] = mask
            full_masks.append(canvas)
        return full_masks

    def _segment_everything(self, frame):
        """Return full-frame proposal masks when a proposal segmentor is available."""
        if self.everything_segmentor is None:
            return []
        masks = self.everything_segmentor.segment(frame)
        return [] if masks is None else masks

    def _unique_masks_by_bbox(self, masks):
        """Deduplicate masks cheaply by bounding box."""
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

    def _collect_local_candidates(
        self,
        frame,
        previous_bbox,
        previous_mask,
        tracking_point,
        prompt_mode,
    ):
        """Build a simple local FastSAM proposal pool around the last box."""
        prompt_bbox = expand_bbox(previous_bbox, frame.shape, self.bbox_margin)
        local_masks = []
        local_masks.extend(self._segment_everything_in_bbox(frame, prompt_bbox))
        if not local_masks:
            bbox_masks = self.bbox_segmentor.segment(frame, prompt_bbox)
            if bbox_masks is not None and len(bbox_masks) > 0:
                local_masks.extend(bbox_masks)
        return self._unique_masks_by_bbox(local_masks)

    def _collect_recovery_candidates(
        self,
        frame,
        previous_bbox,
        previous_mask,
        tracking_point,
        prompt_mode,
    ):
        """Staged recovery: try local-expanded candidates first, then full-frame as fallback."""
        # Stage 1: Try expanded local region around the last known position
        local_candidates = self._collect_local_candidates(
            frame, previous_bbox, previous_mask, tracking_point, prompt_mode
        )

        # If we found reasonable local candidates, use those first
        if len(local_candidates) >= 2:
            return local_candidates

        # Stage 2: Fallback to full-frame if local search is sparse
        full_frame_masks = self._segment_everything(frame)
        if full_frame_masks is None or len(full_frame_masks) == 0:
            return local_candidates

        # Combine and deduplicate
        combined = list(local_candidates) if local_candidates else []
        combined.extend(full_frame_masks)
        return self._unique_masks_by_bbox(combined)

    def _extract_tracked_mask_candidates(self, track_results):
        """Normalize FastSAM track results into `(track_id, mask)` pairs."""
        if isinstance(track_results, list):
            if not track_results:
                return []
            track_results = track_results[0]

        if track_results is None or track_results.masks is None:
            return []

        masks = track_results.masks.data.cpu().numpy()
        target_shape = None
        if getattr(track_results, "orig_img", None) is not None:
            target_shape = track_results.orig_img.shape[:2]
        track_ids = None
        if track_results.boxes is not None and getattr(track_results.boxes, "id", None) is not None:
            track_ids = track_results.boxes.id.int().cpu().tolist()

        candidates = []
        for index, mask in enumerate(masks):
            if target_shape is not None and mask.shape != target_shape:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (target_shape[1], target_shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            track_id = None if track_ids is None or index >= len(track_ids) else int(track_ids[index])
            candidates.append((track_id, mask))
        return candidates

    def _candidate_for_track_id(self, candidates, track_id):
        """Return one tracked `(track_id, mask)` pair for an active FastSAM ID."""
        if track_id is None:
            return None
        for candidate_track_id, mask in candidates:
            if candidate_track_id == track_id:
                return candidate_track_id, mask
        return None

    def _track_id_for_mask(self, candidates, target_mask, target_bbox=None):
        """Resolve which FastSAM track ID best matches a scored candidate mask."""
        if target_mask is None:
            return None
        if target_bbox is None:
            target_bbox = mask_to_bbox(target_mask)
        if target_bbox is None:
            return None

        best_track_id = None
        best_score = None
        for candidate_track_id, candidate_mask in candidates:
            candidate_bbox = mask_to_bbox(candidate_mask)
            if candidate_bbox is None:
                continue
            overlap_score = (0.7 * bbox_iou(candidate_bbox, target_bbox)) + (
                0.3 * mask_iou(candidate_mask, target_mask)
            )
            if best_score is None or overlap_score > best_score:
                best_track_id = candidate_track_id
                best_score = overlap_score
        return best_track_id

    def _track_local_fastsam(self, frame, previous_mask, previous_bbox):
        """Use Ultralytics FastSAM tracking exactly for the local tracking stage."""
        track_results = self.tracking_segmentor._run_track_model(
            frame,
            persist=self._local_track_ready,
            conf=self.local_tracking["track_confidence"],
        )
        self._local_track_ready = True
        track_candidates = self._extract_tracked_mask_candidates(track_results)

        if not track_candidates:
            self._store_candidate_debug("local", [])
            return None, None, None

        candidate_masks = [mask for _track_id, mask in track_candidates]
        local_mask, local_embedding, local_metrics = self._choose_best_mask_spatial_only(
            candidate_masks,
            previous_mask=previous_mask,
            previous_bbox=previous_bbox,
            candidate_context="local",
        )
        if local_mask is None:
            return None, None, None

        matched_track_id = None
        if self._local_track_id is not None:
            for track_id, mask in track_candidates:
                if track_id == self._local_track_id:
                    matched_track_id = track_id
                    local_mask = mask
                    local_metrics = {
                        "score": 1.0,
                        "score_mode": "track_id",
                        "candidate_bbox": mask_to_bbox(mask),
                        "bbox_iou": bbox_iou(mask_to_bbox(mask), previous_bbox)
                        if mask_to_bbox(mask) is not None
                        else 0.0,
                        "mask_iou": mask_iou(mask, previous_mask),
                        "distance": 0.0
                        if mask_to_bbox(mask) is None
                        else center_distance(mask_to_bbox(mask), previous_bbox),
                        "area_ratio": (bbox_area(mask_to_bbox(mask)) / max(1.0, float(bbox_area(previous_bbox))))
                        if mask_to_bbox(mask) is not None
                        else 1.0,
                    }
                    break
            if matched_track_id is None:
                return None, None, None
        else:
            selected_bbox = mask_to_bbox(local_mask)
            best_match = -1.0
            for track_id, mask in track_candidates:
                candidate_bbox = mask_to_bbox(mask)
                if selected_bbox is None or candidate_bbox is None:
                    continue
                overlap = bbox_iou(candidate_bbox, selected_bbox)
                if overlap > best_match:
                    best_match = overlap
                    matched_track_id = track_id

        self._local_track_id = matched_track_id
        return local_mask, local_embedding, local_metrics

    def _track_next_frame(
        self,
        frame,
        previous_mask,
        previous_bbox,
        previous_embedding,
        initial_embedding,
        embedding_memory,
        semantic_memory,
        initial_area_reference,
        recent_area_reference,
        semantic_prompt,
        missed_frames,
        pending_global,
        stable_local_frames,
        recovery_ready,
        prompt_mode,
        tracking_point,
    ):
        """Try local tracking first, then escalate to full-frame recovery if needed."""
        debug_info = {
            "local": None,
            "global": None,
            "decision": None,
        }
        # Local search is the normal path: keep proposals near the last accepted box
        # so we preserve identity and avoid paying full-frame recovery costs.
        local_mask, local_embedding, local_metrics = self._track_local_fastsam(
            frame,
            previous_mask,
            previous_bbox,
        )
        debug_info["local"] = self._last_candidate_debug("local")

        local_score = 0.0 if local_metrics is None else local_metrics["score"]
        if self.disable_reid:
            local_plausible = local_mask is not None
        else:
            local_plausible = self._accept_simple_local(
                local_mask,
                previous_mask,
                previous_bbox,
            )
        debug_info["decision"] = {
            "local_score": round(float(local_score), 4),
            "local_plausible": bool(local_plausible),
            "local_threshold": round(
                float(self._local_threshold(local_mask, previous_mask, previous_bbox, local_metrics)), 4
            )
            if local_mask is not None
            else None,
        }
        trusted_local = local_metrics is not None and local_metrics.get("trusted_continuity", 0.0) >= 1.0
        debug_info["decision"]["trusted_local"] = bool(trusted_local)
        if (
            local_mask is not None
            and local_plausible
            and (local_score >= debug_info["decision"]["local_threshold"] or trusted_local)
        ):
            local_bbox = mask_to_bbox(local_mask)
            if local_bbox is not None:
                if not self.disable_reid and local_embedding is None:
                    local_embedding = self.reid.encode_mask(frame, local_mask)
                debug_info["decision"]["result"] = "local"
                self._last_debug = debug_info if self.debug else None
                return (
                    local_mask,
                    clamp_bbox(local_bbox, frame.shape),
                    local_embedding,
                    local_score,
                    "local",
                    0,
                    None,
                    local_metrics,
                )

        should_try_global = not self.disable_reid
        if should_try_global:
            # Local FastSAM failed, so score the raw full-frame FastSAM masks with ReID.
            raw_global_masks = self._segment_everything(frame)
            global_masks = self._build_global_recovery_candidates(raw_global_masks, previous_bbox)
            global_mask, global_embedding, global_metrics = self._choose_best_mask(
                frame,
                global_masks,
                reference_embedding=previous_embedding,
                anchor_embedding=initial_embedding,
                memory_embeddings=embedding_memory,
                semantic_memory=semantic_memory,
                recent_area_reference=recent_area_reference,
                semantic_prompt=semantic_prompt,
                previous_mask=previous_mask,
                previous_bbox=previous_bbox,
                stable_local_frames=stable_local_frames,
                candidate_context="global",
            )
            debug_info["global"] = self._last_candidate_debug("global")
            global_score = 0.0 if global_metrics is None else global_metrics["score"]
            if global_mask is not None and self._accept_global_recovery(
                frame,
                global_mask,
                global_metrics,
                previous_mask,
                previous_bbox,
                initial_area_reference,
                recent_area_reference,
                prompt_mode,
                None,
            ):
                global_bbox = mask_to_bbox(global_mask)
                if global_bbox is not None:
                    self._local_track_id = None
                    self._local_track_ready = False
                    debug_info["decision"]["result"] = "global-confirmed"
                    self._last_debug = debug_info if self.debug else None
                    return (
                        global_mask,
                        clamp_bbox(global_bbox, frame.shape),
                        global_embedding,
                        global_score,
                        "global-confirmed",
                        0,
                        None,
                        global_metrics,
                    )

        if self.disable_reid:
            debug_info["decision"]["result"] = "lost"
            self._last_debug = debug_info if self.debug else None
            return None, None, None, 0.0, "lost", 1, pending_global, None
        missed_frames += 1
        if missed_frames > self.max_missed_frames:
            debug_info["decision"]["result"] = "lost"
            self._last_debug = debug_info if self.debug else None
            return None, None, None, 0.0, "lost", missed_frames, pending_global, None
        debug_info["decision"]["result"] = "stale"
        self._last_debug = debug_info if self.debug else None
        return previous_mask, previous_bbox, previous_embedding, 0.0, "stale", missed_frames, pending_global, None

    def _build_global_recovery_candidates(self, raw_global_masks, previous_bbox):
        """Use the raw full-frame FastSAM candidate set for ReID recovery."""
        if raw_global_masks is None:
            return []
        return self._unique_masks_by_bbox(list(raw_global_masks))

    def _choose_best_mask(
        self,
        frame,
        masks,
        reference_embedding,
        anchor_embedding,
        memory_embeddings=None,
        semantic_memory=None,
        recent_area_reference=None,
        semantic_prompt=None,
        previous_mask=None,
        previous_bbox=None,
        stable_local_frames=0,
        tracking_point=None,
        candidate_context="local",
    ):
        """Score candidate masks with appearance first, then continuity cues."""
        score_cfg = self.scoring["candidate"]
        semantic_cfg = self.scoring["semantic_rerank"]
        # Use simpler scoring when ReID is disabled
        if self.disable_reid:
            return self._choose_best_mask_spatial_only(
                masks,
                recent_area_reference,
                previous_mask,
                previous_bbox,
            )

        scored_masks = []
        for mask in masks:
            candidate_bbox = mask_to_bbox(mask)
            if candidate_bbox is None:
                continue
            scored_masks.append((mask, candidate_bbox))

        encode_masks = getattr(self.reid, "encode_masks", None)
        candidate_embeddings = (
            encode_masks(frame, [mask for mask, _bbox in scored_masks])
            if callable(encode_masks)
            else [self.reid.encode_mask(frame, mask) for mask, _bbox in scored_masks]
        )
        if candidate_embeddings is None:
            candidate_embeddings = []

        candidates = []

        for index, (mask, candidate_bbox) in enumerate(scored_masks):
            candidate_embedding = candidate_embeddings[index] if index < len(candidate_embeddings) else None
            if candidate_embedding is None:
                continue

            live_components = self.reid.compare_embeddings(candidate_embedding, reference_embedding)
            anchor_components = self.reid.compare_embeddings(candidate_embedding, anchor_embedding)
            memory_summary = self._memory_similarity_summary(candidate_embedding, memory_embeddings)
            semantic_memory_summary = self._semantic_memory_similarity_summary(candidate_embedding, semantic_memory)
            live_clip_available = (
                reference_embedding is not None
                and reference_embedding.get("clip") is not None
                and candidate_embedding.get("clip") is not None
            )
            anchor_clip_available = (
                anchor_embedding is not None
                and anchor_embedding.get("clip") is not None
                and candidate_embedding.get("clip") is not None
            )
            clip_available = live_clip_available and anchor_clip_available
            live_similarity = live_components["overall"]
            anchor_similarity = anchor_components["overall"]
            memory_similarity = memory_summary["overall"]
            memory_clip = memory_summary["clip"]
            memory_appearance = memory_summary["appearance"]
            semantic_memory_similarity = semantic_memory_summary["overall"]
            semantic_memory_clip = semantic_memory_summary["clip"]
            clip_floor = min(live_components["clip"], anchor_components["clip"]) if clip_available else None
            color_floor = min(live_components["color"], anchor_components["color"])
            component_floor = min(live_components["appearance"], anchor_components["appearance"])
            if clip_floor is not None:
                component_floor = min(component_floor, clip_floor)
            identity_floor = min(live_similarity, anchor_similarity)
            identity_gap = abs(live_similarity - anchor_similarity)
            # The live reference adapts over time, while the anchor resists drift.
            warmup_weight = self._warmup_progress(stable_local_frames)
            live_weight = score_cfg["warmup_live_base"] + (score_cfg["warmup_live_gain"] * warmup_weight)
            anchor_weight = score_cfg["warmup_anchor_base"] - (score_cfg["warmup_anchor_decay"] * warmup_weight)
            memory_weight = score_cfg["warmup_memory_base"] - (score_cfg["warmup_memory_decay"] * warmup_weight)
            score = (
                (live_weight * live_similarity)
                + (anchor_weight * anchor_similarity)
                + (memory_weight * memory_similarity)
            )
            if semantic_memory_similarity > 0.0:
                score += score_cfg["semantic_memory_bonus"] * semantic_memory_similarity
            score += score_cfg["identity_floor_bonus"] * identity_floor
            score -= score_cfg["identity_gap_penalty"] * identity_gap
            if clip_floor is not None:
                score += score_cfg["clip_floor_bonus"] * clip_floor
            if memory_clip > 0.0:
                score += score_cfg["memory_clip_bonus"] * memory_clip
            if memory_appearance > 0.0:
                score += score_cfg["memory_appearance_bonus"] * memory_appearance
            if semantic_memory_clip > 0.0:
                score += score_cfg["semantic_memory_clip_bonus"] * semantic_memory_clip
            score += score_cfg["color_floor_bonus"] * color_floor
            area_ratio = 1.0
            area_reference = recent_area_reference
            if area_reference is None and previous_bbox is not None:
                area_reference = max(1.0, float(bbox_area(previous_bbox)))
            if area_reference is not None:
                area_ratio = bbox_area(candidate_bbox) / max(1.0, float(area_reference))

            if previous_mask is not None and previous_bbox is not None:
                candidate_mask_iou = mask_iou(mask, previous_mask)
                candidate_bbox_iou = bbox_iou(candidate_bbox, previous_bbox)
                candidate_distance = center_distance(candidate_bbox, previous_bbox)
                previous_width = max(1.0, float(previous_bbox[2] - previous_bbox[0]))
                previous_height = max(1.0, float(previous_bbox[3] - previous_bbox[1]))
                previous_span = max(previous_width, previous_height)
                motion_ratio = candidate_distance / previous_span
                pose_relax = self._pose_change_relaxation(
                    anchor_similarity,
                    identity_floor,
                    clip_floor,
                    candidate_bbox_iou,
                    candidate_mask_iou,
                    motion_ratio,
                )
                if candidate_context != "global":
                    clip_pose_scale = 1.0 - (0.75 * pose_relax)
                    if (
                        anchor_similarity >= score_cfg["local_anchor_bonus_anchor"]
                        and live_similarity >= score_cfg["local_anchor_bonus_live"]
                    ):
                        score += score_cfg["local_anchor_bonus"]
                    if clip_floor is not None and clip_floor < score_cfg["local_clip_floor_low"]:
                        score -= score_cfg["local_clip_floor_penalty_low"] * clip_pose_scale
                    elif clip_floor is not None and clip_floor < score_cfg["local_clip_floor_mid"]:
                        score -= score_cfg["local_clip_floor_penalty_mid"] * clip_pose_scale
                    if color_floor < score_cfg["local_color_floor_low"]:
                        score -= score_cfg["local_color_penalty_low"]
                    if component_floor < score_cfg["local_component_floor_low"]:
                        score -= score_cfg["local_component_penalty_low"] * (1.0 - (0.55 * pose_relax))
                    if identity_floor < score_cfg["local_identity_floor_low"]:
                        score -= score_cfg["local_identity_floor_penalty_low"] * (1.0 - (0.7 * pose_relax))
                    elif identity_floor < score_cfg["local_identity_floor_mid"]:
                        score -= score_cfg["local_identity_floor_penalty_mid"] * (1.0 - (0.7 * pose_relax))
                    if identity_gap > score_cfg["local_identity_gap_high"]:
                        score -= score_cfg["local_identity_gap_penalty_high"] * (1.0 - (0.65 * pose_relax))
                    elif identity_gap > score_cfg["local_identity_gap_mid"]:
                        score -= score_cfg["local_identity_gap_penalty_mid"] * (1.0 - (0.65 * pose_relax))
            else:
                candidate_mask_iou = 0.0
                candidate_bbox_iou = 0.0
                candidate_distance = 0.0
                motion_ratio = 0.0
                pose_relax = 0.0

            trusted_continuity_candidate = 0.0
            if previous_mask is not None and previous_bbox is not None:
                if (
                    candidate_bbox_iou >= score_cfg["trusted_bbox_iou"]
                    and candidate_mask_iou >= score_cfg["trusted_mask_iou"]
                    and motion_ratio <= score_cfg["trusted_motion_ratio"]
                    and score_cfg["trusted_area_ratio_min"] <= area_ratio <= score_cfg["trusted_area_ratio_max"]
                ):
                    trusted_continuity_candidate = 1.0

            metrics = {
                "score": score,
                "live_similarity": live_similarity,
                "anchor_similarity": anchor_similarity,
                "memory_similarity": memory_similarity,
                "semantic_memory_similarity": semantic_memory_similarity,
                "identity_floor": identity_floor,
                "identity_gap": identity_gap,
                "component_floor": component_floor,
                "clip_floor": clip_floor,
                "color_floor": color_floor,
                "live_clip_similarity": live_components["clip"],
                "anchor_clip_similarity": anchor_components["clip"],
                "memory_clip_similarity": memory_clip,
                "memory_appearance_similarity": memory_appearance,
                "semantic_memory_clip_similarity": semantic_memory_clip,
                "clip_available": 1.0 if clip_available else 0.0,
                "live_color_similarity": live_components["color"],
                "anchor_color_similarity": anchor_components["color"],
                "semantic_similarity": None,
                "area_ratio": area_ratio,
                "candidate_bbox": candidate_bbox,
                "bbox_iou": candidate_bbox_iou,
                "mask_iou": candidate_mask_iou,
                "distance": candidate_distance,
                "motion_ratio": motion_ratio,
                "pose_relaxation": pose_relax,
                "trusted_continuity_candidate": trusted_continuity_candidate,
            }
            candidates.append((score, mask, candidate_embedding, metrics))

        if not candidates:
            self._store_candidate_debug(candidate_context, [])
            return None, None, None
        candidates.sort(key=lambda item: item[0], reverse=True)
        self._store_candidate_debug(candidate_context, candidates)
        if (
            semantic_prompt
            and candidate_context == "global"
            and self.text_prompt_ranker is not None
            and self.text_prompt_ranker.available
        ):
            rerank_count = min(int(semantic_cfg["rerank_count"]), len(candidates))
            reranked = []
            for score, mask, candidate_embedding, metrics in candidates[:rerank_count]:
                semantic_similarity = self.text_prompt_ranker.score_mask(frame, mask, semantic_prompt)
                adjusted_score = score
                if semantic_similarity >= 0.0:
                    adjusted_score += semantic_cfg["bonus_weight"] * semantic_similarity
                    if semantic_similarity < semantic_cfg["low_cutoff"]:
                        adjusted_score -= semantic_cfg["low_penalty"]
                    elif semantic_similarity < semantic_cfg["mid_cutoff"]:
                        adjusted_score -= semantic_cfg["mid_penalty"]
                updated_metrics = dict(metrics)
                updated_metrics["semantic_similarity"] = semantic_similarity
                updated_metrics["score"] = adjusted_score
                reranked.append((adjusted_score, mask, candidate_embedding, updated_metrics))
            candidates = reranked + candidates[rerank_count:]
            candidates.sort(key=lambda item: item[0], reverse=True)
            self._store_candidate_debug(candidate_context, candidates)

        best_score, best_mask, best_embedding, best_metrics = candidates[0]
        best_metrics["score"] = best_score
        return best_mask, best_embedding, best_metrics

    def _store_candidate_debug(self, context, candidates):
        """Capture candidate metrics for later offline debugging."""
        if not self.debug:
            return
        rows = []
        for score, _mask, _embedding, metrics in candidates[: self.debug_top_k]:
            clip_value = metrics.get("clip_floor")
            semantic_value = metrics.get("semantic_similarity")
            candidate_bbox = metrics.get("candidate_bbox")
            rows.append(
                {
                    "score": round(float(score), 4),
                    "score_mode": metrics.get("score_mode", "reid"),
                    "live": round(float(metrics.get("live_similarity", 0.0)), 4),
                    "anchor": round(float(metrics.get("anchor_similarity", 0.0)), 4),
                    "memory": round(float(metrics.get("memory_similarity", 0.0)), 4),
                    "semantic_memory": round(float(metrics.get("semantic_memory_similarity", 0.0)), 4),
                    "clip": None if clip_value is None else round(float(clip_value), 4),
                    "identity_floor": round(float(metrics.get("identity_floor", 0.0)), 4),
                    "identity_gap": round(float(metrics.get("identity_gap", 0.0)), 4),
                    "component_floor": round(float(metrics.get("component_floor", 0.0)), 4),
                    "color_floor": round(float(metrics.get("color_floor", 0.0)), 4),
                    "live_clip": round(float(metrics.get("live_clip_similarity", 0.0)), 4),
                    "anchor_clip": round(float(metrics.get("anchor_clip_similarity", 0.0)), 4),
                    "memory_clip": round(float(metrics.get("memory_clip_similarity", 0.0)), 4),
                    "memory_appearance": round(float(metrics.get("memory_appearance_similarity", 0.0)), 4),
                    "semantic_memory_clip": round(float(metrics.get("semantic_memory_clip_similarity", 0.0)), 4),
                    "live_color": round(float(metrics.get("live_color_similarity", 0.0)), 4),
                    "anchor_color": round(float(metrics.get("anchor_color_similarity", 0.0)), 4),
                    "bbox_iou": round(float(metrics.get("bbox_iou", 0.0)), 4),
                    "mask_iou": round(float(metrics.get("mask_iou", 0.0)), 4),
                    "area_ratio": round(float(metrics.get("area_ratio", 0.0)), 4),
                    "distance": round(float(metrics.get("distance", 0.0)), 4),
                    "motion_ratio": round(float(metrics.get("motion_ratio", 0.0)), 4),
                    "trusted": int(metrics.get("trusted_continuity_candidate", 0.0) >= 1.0),
                    "clip_available": int(metrics.get("clip_available", 0.0) >= 1.0),
                    "frame_area_ratio": round(float(metrics.get("frame_area_ratio", 0.0)), 4),
                    "initial_area_ratio": round(float(metrics.get("initial_area_ratio", 0.0)), 4),
                    "recent_area_ratio": round(float(metrics.get("recent_area_ratio", 0.0)), 4),
                    "semantic": None if semantic_value is None else round(float(semantic_value), 4),
                    "candidate_bbox": None if candidate_bbox is None else [int(v) for v in candidate_bbox],
                }
            )
        if self._last_debug is None:
            self._last_debug = {}
        self._last_debug[f"{context}_candidates"] = rows

    def _last_candidate_debug(self, context):
        """Return the most recently stored candidate debug rows for one context."""
        if not self.debug or self._last_debug is None:
            return None
        return self._last_debug.get(f"{context}_candidates")

    def _memory_similarity_summary(self, candidate_embedding, memory_embeddings):
        """Compare a candidate against the buffered memory bank and keep the strongest matches."""
        if not memory_embeddings:
            return {
                "overall": 0.0,
                "clip": 0.0,
                "appearance": 0.0,
            }

        comparisons = []
        for memory_embedding in memory_embeddings:
            comparisons.append(self.reid.compare_embeddings(candidate_embedding, memory_embedding))
        if not comparisons:
            return {"overall": 0.0, "clip": 0.0, "appearance": 0.0}

        top_matches = sorted(comparisons, key=lambda item: item["overall"], reverse=True)[: min(3, len(comparisons))]
        return {
            "overall": max(item["overall"] for item in top_matches),
            "clip": max(item["clip"] for item in top_matches),
            "appearance": max(item["appearance"] for item in top_matches),
        }

    def _semantic_memory_similarity_summary(self, candidate_embedding, semantic_memory):
        """Compare a candidate CLIP image embedding against buffered semantic text memory."""
        candidate_cfg = self.scoring["candidate"]
        candidate_clip = None if candidate_embedding is None else candidate_embedding.get("clip")
        if candidate_clip is None or not semantic_memory:
            return {"overall": 0.0, "clip": 0.0}

        scores = []
        for entry in semantic_memory:
            text_embedding = entry.get("text_embedding")
            if text_embedding is None:
                continue
            score = float(torch.clamp(torch.dot(candidate_clip, text_embedding), -1.0, 1.0))
            scores.append(score)
        if not scores:
            return {"overall": 0.0, "clip": 0.0}

        top_scores = sorted(scores, reverse=True)[: min(3, len(scores))]
        best_score = max(top_scores)
        mean_score = sum(top_scores) / float(len(top_scores))
        return {
            "overall": max(
                0.0,
                (candidate_cfg["semantic_memory_best_weight"] * best_score)
                + (candidate_cfg["semantic_memory_mean_weight"] * mean_score),
            ),
            "clip": max(0.0, best_score),
        }

    def _choose_best_mask_spatial_only(
        self,
        masks,
        recent_area_reference=None,
        previous_mask=None,
        previous_bbox=None,
        candidate_context="local",
    ):
        """Score candidate masks using only spatial/IoU metrics when ReID is disabled."""
        spatial_cfg = self.scoring["spatial_only"]
        candidates = []

        for mask in masks:
            candidate_bbox = mask_to_bbox(mask)
            if candidate_bbox is None:
                continue

            score = spatial_cfg["baseline_score"]
            area_ratio = 1.0
            area_reference = recent_area_reference
            if area_reference is None and previous_bbox is not None:
                area_reference = max(1.0, float(bbox_area(previous_bbox)))
            if area_reference is not None:
                area_ratio = bbox_area(candidate_bbox) / max(1.0, float(area_reference))

            if previous_mask is not None and previous_bbox is not None:
                candidate_mask_iou = mask_iou(mask, previous_mask)
                candidate_bbox_iou = bbox_iou(candidate_bbox, previous_bbox)
                candidate_distance = center_distance(candidate_bbox, previous_bbox)
                # Primary scoring based on spatial continuity
                score = (
                    spatial_cfg["base_score"]
                    + (spatial_cfg["bbox_iou_weight"] * candidate_bbox_iou)
                    + (spatial_cfg["mask_iou_weight"] * candidate_mask_iou)
                )
                score -= spatial_cfg["distance_penalty_weight"] * candidate_distance
                # Penalize large deviations from expected area
                if area_ratio < spatial_cfg["area_ratio_min_1"] or area_ratio > spatial_cfg["area_ratio_max_1"]:
                    score -= spatial_cfg["area_penalty_1"]
                elif area_ratio < spatial_cfg["area_ratio_min_2"] or area_ratio > spatial_cfg["area_ratio_max_2"]:
                    score -= spatial_cfg["area_penalty_2"]
            else:
                candidate_mask_iou = 0.0
                candidate_bbox_iou = 0.0
                candidate_distance = 0.0

            metrics = {
                "score_mode": "spatial",
                "reid_score": candidate_bbox_iou if previous_bbox is not None else score,
                "candidate_bbox": candidate_bbox,
                "bbox_iou": candidate_bbox_iou,
                "mask_iou": candidate_mask_iou,
                "distance": candidate_distance,
                "area_ratio": area_ratio,
                "live_similarity": 0.0,
                "anchor_similarity": 0.0,
                "identity_floor": 0.0,
                "identity_gap": 0.0,
                "component_floor": 0.0,
                "clip_floor": 0.0,
                "color_floor": 0.0,
                "semantic_similarity": None,
            }

            candidates.append((score, mask, None, metrics))

        if not candidates:
            self._store_candidate_debug(candidate_context, [])
            return None, None, None
        candidates.sort(key=lambda item: item[0], reverse=True)
        self._store_candidate_debug(candidate_context, candidates)

        best_score, best_mask, best_embedding, best_metrics = candidates[0]
        best_metrics["score"] = best_score
        return best_mask, best_embedding, best_metrics

    def _prefilter_masks(
        self,
        masks,
        previous_bbox,
        top_k,
        distance_scale,
        min_area_ratio,
        max_area_ratio,
        previous_mask=None,
        tracking_point=None,
        prefer_fragment=False,
    ):
        """Use cheap geometry to cut down the number of masks sent to the appearance encoder."""
        if previous_bbox is None:
            return masks[:top_k]
        cfg = self.local_tracking["prefilter"]

        previous_area = max(1.0, float(bbox_area(previous_bbox)))
        previous_width = max(1.0, float(previous_bbox[2] - previous_bbox[0]))
        previous_height = max(1.0, float(previous_bbox[3] - previous_bbox[1]))
        previous_span = max(previous_width, previous_height)

        ranked = []
        for mask in masks:
            candidate_bbox = mask_to_bbox(mask)
            if candidate_bbox is None:
                continue

            area_ratio = bbox_area(candidate_bbox) / previous_area
            if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
                continue

            overlap = bbox_iou(candidate_bbox, previous_bbox)
            mask_overlap = 0.0 if previous_mask is None else mask_iou(mask, previous_mask)
            distance = center_distance(candidate_bbox, previous_bbox)
            if distance > (distance_scale * previous_span):
                continue

            point_bonus = 0.0
            if tracking_point is not None:
                px, py = int(tracking_point[0]), int(tracking_point[1])
                if 0 <= py < mask.shape[0] and 0 <= px < mask.shape[1] and mask[py, px] > 0:
                    point_bonus = cfg["point_bonus"]

            cheap_score = (
                (cfg["bbox_overlap_weight"] * overlap)
                + (cfg["mask_overlap_weight"] * mask_overlap)
                + point_bonus
                - (cfg["distance_penalty_weight"] * distance)
                - (cfg["area_penalty_weight"] * abs(area_ratio - 1.0))
            )
            if prefer_fragment:
                if area_ratio <= cfg["fragment_bonus_max_area_ratio"]:
                    cheap_score += cfg["fragment_bonus"]
                cheap_score -= cfg["fragment_large_area_penalty_weight"] * max(0.0, area_ratio - 1.0)
            ranked.append((cheap_score, mask))

        if not ranked:
            return []

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [mask for _score, mask in ranked[:top_k]]

    def _local_threshold(self, candidate_mask, previous_mask, previous_bbox, local_metrics):
        """Return the acceptance threshold for local tracking on this frame."""
        cfg = self.local_tracking["threshold_adjustments"]
        candidate_bbox = mask_to_bbox(candidate_mask)
        if candidate_bbox is None:
            return self.reid_threshold

        threshold = self.reid_threshold
        overlap = bbox_iou(candidate_bbox, previous_bbox)
        mask_overlap = mask_iou(candidate_mask, previous_mask)
        width = max(1.0, float(previous_bbox[2] - previous_bbox[0]))
        height = max(1.0, float(previous_bbox[3] - previous_bbox[1]))
        previous_span = max(width, height)
        distance = center_distance(candidate_bbox, previous_bbox)
        motion_ratio = distance / previous_span
        frame_area = max(1.0, float(candidate_mask.shape[0] * candidate_mask.shape[1]))
        candidate_frame_ratio = bbox_area(candidate_bbox) / frame_area
        score_mode = None if local_metrics is None else local_metrics.get("score_mode")
        if self.disable_reid or score_mode == "spatial":
            threshold = cfg["spatial_base"]
            if overlap >= cfg["spatial_overlap_bbox_1"] or mask_overlap >= cfg["spatial_overlap_mask_1"]:
                threshold = cfg["spatial_value_1"]
            if overlap >= cfg["spatial_overlap_bbox_2"] or mask_overlap >= cfg["spatial_overlap_mask_2"]:
                threshold = cfg["spatial_value_2"]
            area_ratio = None if local_metrics is None else local_metrics.get("area_ratio")
            if area_ratio is not None and (area_ratio < cfg["spatial_area_ratio_min_1"] or area_ratio > cfg["spatial_area_ratio_max_1"]):
                threshold += cfg["spatial_area_penalty_1"]
            elif area_ratio is not None and (area_ratio < cfg["spatial_area_ratio_min_2"] or area_ratio > cfg["spatial_area_ratio_max_2"]):
                threshold += cfg["spatial_area_penalty_2"]
            if motion_ratio > self.local_motion_gate:
                threshold += cfg["spatial_motion_penalty_high"]
            elif motion_ratio > cfg["spatial_motion_threshold_mid"]:
                threshold += cfg["spatial_motion_penalty_mid"]
            if overlap < cfg["spatial_low_overlap_bbox_1"] and mask_overlap < cfg["spatial_low_overlap_mask_1"]:
                threshold += cfg["spatial_low_overlap_penalty_1"]
            elif overlap < cfg["spatial_low_overlap_bbox_2"] and mask_overlap < cfg["spatial_low_overlap_mask_2"]:
                threshold += cfg["spatial_low_overlap_penalty_2"]
            return threshold

        anchor_similarity = 0.0 if local_metrics is None else local_metrics.get("anchor_similarity", 0.0)
        live_similarity = 0.0 if local_metrics is None else local_metrics.get("live_similarity", 0.0)
        identity_floor = 0.0 if local_metrics is None else local_metrics.get("identity_floor", 0.0)
        clip_floor = None if local_metrics is None else local_metrics.get("clip_floor")
        clip_available = False if local_metrics is None else local_metrics.get("clip_available", 0.0) >= 1.0
        live_clip_similarity = 0.0 if local_metrics is None else local_metrics.get("live_clip_similarity", 0.0)
        anchor_clip_similarity = 0.0 if local_metrics is None else local_metrics.get("anchor_clip_similarity", 0.0)
        component_floor = 0.0 if local_metrics is None else local_metrics.get("component_floor", 0.0)
        identity_gap = 0.0 if local_metrics is None else local_metrics.get("identity_gap", 0.0)
        semantic_similarity = None if local_metrics is None else local_metrics.get("semantic_similarity")
        metrics_distance = distance if local_metrics is None else local_metrics.get("distance", distance)
        trusted_continuity = 0.0 if local_metrics is None else local_metrics.get("trusted_continuity", 0.0)
        pose_relax = 0.0 if local_metrics is None else local_metrics.get("pose_relaxation", 0.0)
        if overlap >= cfg["spatial_overlap_bbox_1"] or mask_overlap >= cfg["spatial_overlap_mask_1"]:
            threshold = max(self.reid_threshold - cfg["overlap_reduce_1"], cfg["overlap_floor_1"])
        if trusted_continuity >= cfg["trusted_continuity_threshold"]:
            threshold = min(
                threshold,
                max(self.reid_threshold - cfg["trusted_continuity_reduce"], cfg["trusted_continuity_floor"]),
            )
        if anchor_similarity >= cfg["anchor_similarity_high"]:
            threshold = min(threshold, max(self.reid_threshold - cfg["anchor_high_reduce"], cfg["anchor_high_floor"]))
        if anchor_similarity >= cfg["anchor_similarity_pair"] and live_similarity >= cfg["live_similarity_pair"]:
            threshold = min(threshold, max(self.reid_threshold - cfg["anchor_pair_reduce"], cfg["anchor_pair_floor"]))
        if identity_floor < cfg["identity_floor_low"]:
            threshold += cfg["identity_floor_penalty_low"]
        elif identity_floor < cfg["identity_floor_mid"]:
            threshold += cfg["identity_floor_penalty_mid"]
        if clip_available and clip_floor is not None:
            clip_pose_scale = 1.0 - (0.75 * pose_relax)
            if clip_floor < cfg["clip_floor_low"]:
                threshold += cfg["clip_floor_penalty_low"] * clip_pose_scale
            elif clip_floor < cfg["clip_floor_mid"]:
                threshold += cfg["clip_floor_penalty_mid"] * clip_pose_scale
            strong_continuity = overlap >= cfg["strong_continuity_bbox_iou"] or mask_overlap >= cfg["strong_continuity_mask_iou"]
            very_strong_continuity = overlap >= cfg["very_strong_continuity_bbox_iou"] or mask_overlap >= cfg["very_strong_continuity_mask_iou"]
            # During motion: be stricter about CLIP matching to force recovery on identity drift
            if motion_ratio > cfg["motion_clip_threshold"]:
                if live_clip_similarity < cfg["motion_clip_low"] and anchor_clip_similarity < cfg["motion_clip_low"]:
                    threshold += cfg["motion_clip_penalty_low"] * clip_pose_scale
                elif live_clip_similarity < cfg["motion_clip_mid"] and anchor_clip_similarity < cfg["motion_clip_mid"]:
                    threshold += cfg["motion_clip_penalty_mid"] * clip_pose_scale
            elif (not very_strong_continuity) and live_clip_similarity < cfg["clip_similarity_low"] and anchor_clip_similarity < cfg["clip_similarity_low"]:
                threshold += cfg["clip_penalty_low"] * clip_pose_scale
            elif (not strong_continuity) and live_clip_similarity < cfg["clip_similarity_mid"] and anchor_clip_similarity < cfg["clip_similarity_mid"]:
                threshold += cfg["clip_penalty_mid"] * clip_pose_scale
        if component_floor < cfg["component_floor_low"]:
            threshold += cfg["component_penalty_low"] * (1.0 - (0.55 * pose_relax))
        if identity_gap > cfg["identity_gap_high"]:
            threshold += cfg["identity_gap_penalty_high"]
        elif identity_gap > cfg["identity_gap_mid"]:
            threshold += cfg["identity_gap_penalty_mid"]
        if semantic_similarity is not None:
            if semantic_similarity < cfg["semantic_similarity_low"]:
                threshold += cfg["semantic_penalty_low"]
            elif semantic_similarity < cfg["semantic_similarity_mid"]:
                threshold += cfg["semantic_penalty_mid"]
        if metrics_distance <= (cfg["near_distance_scale"] * previous_span):
            threshold = min(threshold, max(self.reid_threshold - cfg["near_distance_reduce"], cfg["near_distance_floor"]))
        if overlap >= cfg["high_overlap_bbox_iou"]:
            threshold = min(threshold, max(self.reid_threshold - cfg["high_overlap_reduce"], cfg["high_overlap_floor"]))

        if self._low_res_mode():
            if overlap < cfg["low_res_overlap_bbox_iou"] and mask_overlap < cfg["low_res_overlap_mask_iou"]:
                threshold += cfg["low_res_penalty_high"] * self._small_target_penalty_scale(
                    candidate_frame_ratio,
                    cfg,
                    overlap,
                    mask_overlap,
                    motion_ratio,
                )
            elif overlap < cfg["low_res_overlap_bbox_iou_mid"] and mask_overlap < cfg["low_res_overlap_mask_iou_mid"]:
                threshold += cfg["low_res_penalty_mid"] * self._small_target_penalty_scale(
                    candidate_frame_ratio,
                    cfg,
                    overlap,
                    mask_overlap,
                    motion_ratio,
                )
        # More aggressive shake detection: penalize motion-induced drift harder
        if motion_ratio > self.local_motion_gate:
            threshold += cfg["motion_penalty_high"]
        elif motion_ratio > cfg["motion_penalty_vhigh_threshold"]:
            threshold += cfg["motion_penalty_vhigh"]
        elif motion_ratio > cfg["motion_penalty_high_threshold"]:
            threshold += cfg["motion_penalty_high_mid"]
        elif motion_ratio > cfg["motion_penalty_mid_threshold"]:
            threshold += cfg["motion_penalty_mid"]
        if overlap < cfg["low_overlap_bbox_iou_1"] and mask_overlap < cfg["low_overlap_mask_iou_1"]:
            threshold += cfg["low_overlap_penalty_1"]
        elif overlap < cfg["low_overlap_bbox_iou_2"] and mask_overlap < cfg["low_overlap_mask_iou_2"]:
            threshold += cfg["low_overlap_penalty_2"]
        if overlap >= cfg["strong_overlap_bbox_iou"] or mask_overlap >= cfg["strong_overlap_mask_iou"]:
            threshold = min(threshold, max(self.reid_threshold - cfg["strong_overlap_reduce"], cfg["strong_overlap_floor"]))
        if self._small_target_continuity(candidate_frame_ratio, cfg, overlap, mask_overlap, motion_ratio):
            threshold = max(cfg["small_target_threshold_floor"], threshold - cfg["small_target_threshold_relief"])
        return threshold

    @staticmethod
    def _small_target_continuity(frame_ratio, cfg, bbox_overlap, mask_overlap, motion_ratio):
        """Return true when a tiny candidate has enough continuity to deserve leniency."""
        if frame_ratio > cfg["small_target_frame_ratio"]:
            return False
        overlap_ok = bbox_overlap >= cfg["small_target_overlap_bbox"] or mask_overlap >= cfg["small_target_overlap_mask"]
        return overlap_ok and motion_ratio <= cfg["small_target_motion_ratio"]

    def _small_target_penalty_scale(self, frame_ratio, cfg, bbox_overlap, mask_overlap, motion_ratio):
        """Reduce low-resolution penalties for visible tiny targets with local continuity."""
        if self._small_target_continuity(frame_ratio, cfg, bbox_overlap, mask_overlap, motion_ratio):
            return cfg["small_target_low_res_penalty_scale"]
        return 1.0

    def _accept_simple_local(self, candidate_mask, previous_mask, previous_bbox, tracking_point=None):
        """Reject obvious local takeovers such as a hand covering the camera."""
        cfg = self.local_tracking["simple_local"]
        if candidate_mask is None:
            return False

        candidate_bbox = mask_to_bbox(candidate_mask)
        if candidate_bbox is None:
            return False

        bbox_overlap = bbox_iou(candidate_bbox, previous_bbox)
        mask_overlap = mask_iou(candidate_mask, previous_mask)
        previous_area = max(1.0, float(bbox_area(previous_bbox)))
        candidate_area = max(1.0, float(bbox_area(candidate_bbox)))
        area_ratio = candidate_area / previous_area
        distance = center_distance(candidate_bbox, previous_bbox)
        previous_width = max(1.0, float(previous_bbox[2] - previous_bbox[0]))
        previous_height = max(1.0, float(previous_bbox[3] - previous_bbox[1]))
        previous_span = max(previous_width, previous_height)
        motion_ratio = distance / previous_span

        if (
            bbox_overlap >= cfg["strong_bbox_iou"]
            and mask_overlap >= cfg["strong_mask_iou"]
            and area_ratio <= cfg["strong_max_area_ratio"]
            and motion_ratio <= cfg["strong_max_motion_ratio"]
        ):
            return True
        if area_ratio >= cfg["area_ratio_reject_1"] and mask_overlap < cfg["area_ratio_reject_1_mask_iou"]:
            return False
        if area_ratio >= cfg["area_ratio_reject_2"] and bbox_overlap < cfg["area_ratio_reject_2_bbox_iou"]:
            return False
        if (
            motion_ratio > cfg["motion_ratio_reject"]
            and bbox_overlap < cfg["motion_reject_bbox_iou"]
            and mask_overlap < cfg["motion_reject_mask_iou"]
        ):
            return False
        return True

    def _local_track_continuity(
        self, candidate_mask, previous_mask, previous_bbox, recent_area_reference=None, tracking_point=None
    ):
        """Summarize whether the current FastSAM track still looks like the same object."""
        cfg = self.local_tracking["continuity"]
        if candidate_mask is None:
            return {
                "bbox": None,
                "bbox_iou": 0.0,
                "mask_iou": 0.0,
                "area_ratio": 0.0,
                "distance": 0.0,
                "motion_ratio": float("inf"),
                "simple_local_ok": False,
                "continuity_score": 0.0,
            }

        candidate_bbox = mask_to_bbox(candidate_mask)
        if candidate_bbox is None:
            return {
                "bbox": None,
                "bbox_iou": 0.0,
                "mask_iou": 0.0,
                "area_ratio": 0.0,
                "distance": 0.0,
                "motion_ratio": float("inf"),
                "simple_local_ok": False,
                "continuity_score": 0.0,
            }

        bbox_overlap = bbox_iou(candidate_bbox, previous_bbox)
        mask_overlap = mask_iou(candidate_mask, previous_mask)
        distance = center_distance(candidate_bbox, previous_bbox)
        previous_width = max(1.0, float(previous_bbox[2] - previous_bbox[0]))
        previous_height = max(1.0, float(previous_bbox[3] - previous_bbox[1]))
        previous_span = max(previous_width, previous_height)
        motion_ratio = distance / previous_span

        area_reference = recent_area_reference
        if area_reference is None:
            area_reference = max(1.0, float(bbox_area(previous_bbox)))
        candidate_area = max(1.0, float(bbox_area(candidate_bbox)))
        area_ratio = candidate_area / max(1.0, float(area_reference))

        pose_relax = self._local_pose_geometry_relaxation(
            bbox_overlap,
            mask_overlap,
            area_ratio,
            motion_ratio,
        )

        simple_local_ok = self._accept_simple_local(
            candidate_mask,
            previous_mask,
            previous_bbox,
            tracking_point=tracking_point,
        )

        continuity_score = (
            (cfg["bbox_weight"] * bbox_overlap)
            + (cfg["mask_weight"] * mask_overlap)
            + (cfg["motion_weight"] * max(0.0, 1.0 - min(motion_ratio, 1.0)))
        )
        # During motion, penalize area changes more to detect potential identity switches
        if motion_ratio > cfg["high_motion_threshold"]:
            if area_ratio < cfg["high_motion_area_ratio_min"] or area_ratio > cfg["high_motion_area_ratio_max"]:
                continuity_score -= cfg["high_motion_area_penalty"] * (1.0 - (0.85 * pose_relax))
        elif area_ratio < cfg["area_ratio_min"] or area_ratio > cfg["area_ratio_max"]:
            continuity_score -= cfg["area_penalty"] * (1.0 - (0.85 * pose_relax))
        return {
            "bbox": candidate_bbox,
            "bbox_iou": bbox_overlap,
            "mask_iou": mask_overlap,
            "area_ratio": area_ratio,
            "distance": distance,
            "motion_ratio": motion_ratio,
            "pose_relaxation": pose_relax,
            "simple_local_ok": simple_local_ok,
            "continuity_score": max(0.0, continuity_score),
        }

    def _should_force_reid_from_local_track(self, continuity, tracking_point=None):
        """Escalate to full-frame ReID when the live FastSAM track has clearly drifted or on camera shake."""
        cfg = self.local_tracking["force_recovery"]
        if continuity is None or continuity.get("bbox") is None:
            return True

        bbox_overlap = continuity["bbox_iou"]
        mask_overlap = continuity["mask_iou"]
        area_ratio = continuity["area_ratio"]
        motion_ratio = continuity["motion_ratio"]
        simple_local_ok = continuity["simple_local_ok"]
        pose_relax = continuity.get("pose_relaxation", 0.0)

        if not simple_local_ok:
            return True
        if bbox_overlap < cfg["min_bbox_iou"] and mask_overlap < cfg["min_mask_iou"]:
            return True
        # Aggressive shake detection: escalate to recovery immediately on large motion
        if (
            motion_ratio > cfg["motion_threshold_1"]
            and bbox_overlap < cfg["motion_bbox_iou_1"]
            and mask_overlap < cfg["motion_mask_iou_1"]
            and pose_relax < 0.6
        ):
            return True
        if (
            motion_ratio > cfg["motion_threshold_2"]
            and bbox_overlap < cfg["motion_bbox_iou_2"]
            and mask_overlap < cfg["motion_mask_iou_2"]
            and pose_relax < 0.6
        ):
            return True
        if (
            bbox_overlap < cfg["motion_bbox_iou_3"]
            and mask_overlap < cfg["motion_mask_iou_3"]
            and motion_ratio > cfg["motion_threshold_3"]
            and pose_relax < 0.6
        ):
            return True
        if area_ratio > cfg["large_area_ratio"] and mask_overlap < cfg["large_area_mask_iou"] and pose_relax < 0.5:
            return True
        if (
            area_ratio < cfg["small_area_ratio"]
            and bbox_overlap < cfg["small_area_bbox_iou"]
            and mask_overlap < cfg["small_area_mask_iou"]
            and pose_relax < 0.5
        ):
            return True
        # Lower motion threshold for recovery escalation
        if (
            motion_ratio > cfg["motion_threshold_4"]
            and bbox_overlap < cfg["motion_bbox_iou_4"]
            and mask_overlap < cfg["motion_mask_iou_4"]
            and pose_relax < 0.6
        ):
            return True
        return False

    def _is_plausible_target_mask(
        self,
        frame,
        candidate_mask,
        metrics,
        previous_bbox,
        previous_mask,
        initial_area_reference,
        recent_area_reference,
        prompt_mode,
        tracking_point,
    ):
        """Reject obvious background/blob captures before they can be accepted."""
        cfg = self.recovery["plausibility"]
        if candidate_mask is None:
            return False

        candidate_bbox = mask_to_bbox(candidate_mask)
        if candidate_bbox is None:
            return False

        frame_height, frame_width = frame.shape[:2]
        frame_area = max(1.0, float(frame_height * frame_width))
        candidate_area = max(1.0, float(bbox_area(candidate_bbox)))
        frame_ratio = candidate_area / frame_area
        initial_ratio = candidate_area / max(1.0, float(initial_area_reference))
        recent_ratio = candidate_area / max(1.0, float(recent_area_reference))
        bbox_width = max(1.0, float(candidate_bbox[2] - candidate_bbox[0]))
        bbox_height = max(1.0, float(candidate_bbox[3] - candidate_bbox[1]))
        width_ratio = bbox_width / max(1.0, float(frame_width))
        height_ratio = bbox_height / max(1.0, float(frame_height))

        bbox_overlap = bbox_iou(candidate_bbox, previous_bbox)
        mask_overlap = mask_iou(candidate_mask, previous_mask)
        distance = center_distance(candidate_bbox, previous_bbox)
        previous_width = max(1.0, float(previous_bbox[2] - previous_bbox[0]))
        previous_height = max(1.0, float(previous_bbox[3] - previous_bbox[1]))
        previous_span = max(previous_width, previous_height)
        motion_ratio = distance / previous_span
        pose_relax = 0.0 if metrics is None else self._pose_change_relaxation(
            metrics.get("anchor_similarity", 0.0),
            metrics.get("identity_floor", 0.0),
            metrics.get("clip_floor"),
            bbox_overlap,
            mask_overlap,
            motion_ratio,
        )

        edge_margin_x = max(6.0, 0.04 * float(frame_width))
        edge_margin_y = max(6.0, 0.04 * float(frame_height))
        previous_left_edge = previous_bbox[0] <= edge_margin_x
        previous_right_edge = previous_bbox[2] >= (frame_width - edge_margin_x)
        previous_top_edge = previous_bbox[1] <= edge_margin_y
        previous_bottom_edge = previous_bbox[3] >= (frame_height - edge_margin_y)
        candidate_same_exit_edge = (
            (previous_left_edge and candidate_bbox[0] <= (3.0 * edge_margin_x))
            or (previous_right_edge and candidate_bbox[2] >= (frame_width - (3.0 * edge_margin_x)))
            or (previous_top_edge and candidate_bbox[1] <= (3.0 * edge_margin_y))
            or (previous_bottom_edge and candidate_bbox[3] >= (frame_height - (3.0 * edge_margin_y)))
        )
        previous_on_edge = previous_left_edge or previous_right_edge or previous_top_edge or previous_bottom_edge
        weak_edge_continuity = bbox_overlap < 0.22 and mask_overlap < 0.14
        if previous_on_edge and weak_edge_continuity and not candidate_same_exit_edge:
            return False

        if frame_ratio >= cfg["max_frame_ratio"]:
            return False
        if (
            (width_ratio >= cfg["max_frame_width_ratio"] or height_ratio >= cfg["max_frame_height_ratio"])
            and bbox_overlap < cfg["frame_overlap_bbox_iou"]
            and mask_overlap < cfg["frame_overlap_mask_iou"]
        ):
            return False
        if initial_ratio >= cfg["max_initial_ratio"] and bbox_overlap < cfg["initial_overlap_bbox_iou"] and mask_overlap < cfg["initial_overlap_mask_iou"]:
            return False
        if recent_ratio >= cfg["max_recent_ratio"] and bbox_overlap < cfg["recent_overlap_bbox_iou"] and mask_overlap < cfg["recent_overlap_mask_iou"]:
            return False
        if (
            motion_ratio > max(self.local_motion_gate * cfg["extreme_motion_scale"], cfg["extreme_motion_min"])
            and bbox_overlap < cfg["extreme_motion_bbox_iou"]
            and mask_overlap < cfg["extreme_motion_mask_iou"]
        ):
            return False
        # Reject likely background/planar takeovers before score tuning gets a chance
        # to rescue them. A wall should not survive just because appearance is noisy.
        weak_continuity = (
            bbox_overlap < cfg["trusted_bbox_iou"] and mask_overlap < cfg["trusted_mask_iou"]
        )
        large_takeover = (
            recent_ratio >= cfg["trusted_recent_ratio"]
            or initial_ratio >= cfg["trusted_initial_ratio"]
            or frame_ratio >= (0.65 * cfg["max_frame_ratio"])
            or width_ratio >= (0.92 * cfg["max_frame_width_ratio"])
            or height_ratio >= (0.92 * cfg["max_frame_height_ratio"])
        )
        if weak_continuity and large_takeover and pose_relax < 0.5:
            return False
        # If the candidate still matches the previous object very strongly, do
        # not let the generic blob/background guards throw it away just because
        # the visible region expanded modestly during jitter or partial merge.
        strong_local_continuity = (
            bbox_overlap >= cfg["strong_bbox_iou"]
            and mask_overlap >= cfg["strong_mask_iou"]
            and recent_ratio <= (cfg["strong_recent_ratio"] + (0.8 * pose_relax))
            and initial_ratio <= (cfg["strong_initial_ratio"] + (1.0 * pose_relax))
            and motion_ratio <= (cfg["strong_motion_ratio"] + (0.35 * pose_relax))
        )
        if strong_local_continuity:
            if metrics is not None:
                metrics["frame_area_ratio"] = frame_ratio
                metrics["initial_area_ratio"] = initial_ratio
                metrics["recent_area_ratio"] = recent_ratio
                metrics["trusted_continuity"] = 1.0
            return True

        trusted_continuity = (
            bbox_overlap >= cfg["trusted_bbox_iou"]
            and mask_overlap >= cfg["trusted_mask_iou"]
            and recent_ratio <= (cfg["trusted_recent_ratio"] + (1.0 * pose_relax))
            and initial_ratio <= (cfg["trusted_initial_ratio"] + (1.2 * pose_relax))
            and motion_ratio <= (cfg["trusted_motion_ratio"] + (0.45 * pose_relax))
        )
        if trusted_continuity:
            if metrics is not None:
                metrics["frame_area_ratio"] = frame_ratio
                metrics["initial_area_ratio"] = initial_ratio
                metrics["recent_area_ratio"] = recent_ratio
                metrics["trusted_continuity"] = 1.0
            return True

        if not self.disable_reid and metrics is not None:
            anchor_similarity = metrics.get("anchor_similarity", 0.0)
            identity_floor = metrics.get("identity_floor", 0.0)
            clip_floor = metrics.get("clip_floor", 0.0)
            live_clip_similarity = metrics.get("live_clip_similarity", 0.0)
            anchor_clip_similarity = metrics.get("anchor_clip_similarity", 0.0)
            semantic_similarity = metrics.get("semantic_similarity")
            strong_continuity = bbox_overlap >= cfg["strong_continuity_bbox_iou"] or mask_overlap >= cfg["strong_continuity_mask_iou"]
            very_strong_continuity = bbox_overlap >= cfg["very_strong_continuity_bbox_iou"] or mask_overlap >= cfg["very_strong_continuity_mask_iou"]
            if (not very_strong_continuity) and live_clip_similarity < cfg["clip_similarity_reject_low"] and anchor_clip_similarity < cfg["clip_similarity_reject_low"]:
                if bbox_overlap < cfg["clip_reject_bbox_iou_low"] and mask_overlap < cfg["clip_reject_mask_iou_low"]:
                    return False
            if (not strong_continuity) and live_clip_similarity < cfg["clip_similarity_reject_mid"] and anchor_clip_similarity < cfg["clip_similarity_reject_mid"]:
                if bbox_overlap < cfg["clip_reject_bbox_iou_mid"] and mask_overlap < cfg["clip_reject_mask_iou_mid"]:
                    return False
            if semantic_similarity is not None and semantic_similarity < cfg["semantic_similarity_reject"]:
                if bbox_overlap < cfg["semantic_reject_bbox_iou"] and mask_overlap < cfg["semantic_reject_mask_iou"]:
                    return False
            if anchor_similarity < cfg["anchor_similarity_reject"] and identity_floor < cfg["identity_floor_reject"]:
                if bbox_overlap < cfg["anchor_reject_bbox_iou"] and mask_overlap < cfg["anchor_reject_mask_iou"]:
                    return False
            if clip_floor < cfg["clip_floor_reject"] and pose_relax < 0.5:
                if bbox_overlap < cfg["clip_reject_bbox_iou_mid"] and mask_overlap < cfg["clip_reject_mask_iou_mid"]:
                    return False

        if metrics is not None:
            metrics["frame_area_ratio"] = frame_ratio
            metrics["initial_area_ratio"] = initial_ratio
            metrics["recent_area_ratio"] = recent_ratio
            metrics["trusted_continuity"] = 0.0
        return True

    def _accept_global_recovery(
        self,
        frame,
        global_mask,
        global_metrics,
        previous_mask,
        previous_bbox,
        initial_area_reference,
        recent_area_reference,
        prompt_mode,
        tracking_point,
    ):
        """Decide whether a full-frame recovery candidate is safe enough to trust."""
        cfg = self.recovery["global_acceptance"]
        if global_metrics is None:
            return False
        # When ReID is disabled, use simpler spatial-based criteria
        if self.disable_reid:
            bbox_iou = global_metrics.get("bbox_iou", 0)
            mask_iou = global_metrics.get("mask_iou", 0)
            area_ratio = global_metrics.get("area_ratio", 1.0)
            # Accept if there's reasonable spatial overlap and area consistency
            overlap_ok = bbox_iou >= cfg["spatial_bbox_iou_min"] or mask_iou >= cfg["spatial_mask_iou_min"]
            area_ok = cfg["spatial_area_ratio_min"] <= area_ratio <= cfg["spatial_area_ratio_max"]
            return overlap_ok and area_ok

        recovery_threshold = self.recovery_reid_threshold + (
            cfg["low_res_threshold_boost"] if self._low_res_mode() else 0.0
        )
        score = global_metrics.get("score", 0.0)
        anchor_similarity = global_metrics.get("anchor_similarity", 0.0)
        live_similarity = global_metrics.get("live_similarity", 0.0)
        memory_similarity = global_metrics.get("memory_similarity", 0.0)
        semantic_memory_similarity = global_metrics.get("semantic_memory_similarity", 0.0)
        clip_floor = global_metrics.get("clip_floor")
        clip_available = global_metrics.get("clip_available", 0.0) >= 1.0 and clip_floor is not None
        clip_ok = not clip_available or clip_floor >= cfg["clip_floor_min"]
        support_score = max(live_similarity, memory_similarity, semantic_memory_similarity)
        identity_gap = global_metrics.get("identity_gap", 1.0)
        # During motion/shake, be more lenient with recovery acceptance since embeddings
        # may be degraded due to blur or angle changes but spatial position is reliable
        motion_ratio = global_metrics.get("motion_ratio", 0.0)
        bbox_iou = global_metrics.get("bbox_iou", 0.0)
        mask_iou = global_metrics.get("mask_iou", 0.0)
        candidate_bbox = global_metrics.get("candidate_bbox")
        candidate_frame_ratio = 1.0
        if candidate_bbox is not None:
            frame_area = max(1.0, float(frame.shape[0] * frame.shape[1]))
            candidate_frame_ratio = bbox_area(candidate_bbox) / frame_area
        motion_relax = 0.0
        if motion_ratio > cfg["motion_relax_high_threshold"]:
            motion_relax = self.global_recovery_motion_relax_high
        elif motion_ratio > cfg["motion_relax_medium_threshold"]:
            motion_relax = self.global_recovery_motion_relax_medium

        # Spatial overlap can compensate for weak embeddings during motion
        if bbox_iou >= cfg["overlap_relax_bbox_iou"] or mask_iou >= cfg["overlap_relax_mask_iou"]:
            motion_relax += self.global_recovery_overlap_relax
        if candidate_frame_ratio <= cfg["small_target_frame_ratio"]:
            recovery_threshold -= cfg["small_target_threshold_relief"]
            motion_relax += cfg["small_target_motion_relax"]

        adjusted_threshold = max(recovery_threshold - motion_relax, cfg["absolute_min_score"])
        adjusted_anchor_min = max(
            recovery_threshold - cfg["anchor_score_offset"] - motion_relax,
            self.global_recovery_min_anchor_similarity,
        )
        adjusted_support_min = max(
            cfg["support_base"] - (motion_relax * cfg["support_motion_relax_scale"]),
            self.global_recovery_min_support_score,
        )
        if candidate_frame_ratio <= cfg["small_target_frame_ratio"]:
            adjusted_support_min = max(
                self.global_recovery_min_support_score,
                adjusted_support_min - cfg["small_target_support_relief"],
            )
        adjusted_gap_max = (
            self.global_recovery_max_identity_gap
            if motion_ratio <= cfg["high_motion_identity_gap_threshold"]
            else self.global_recovery_max_identity_gap_high_motion
        )

        # CLIP can be more forgiving during motion
        if motion_ratio > cfg["high_motion_clip_threshold"]:
            clip_ok = not clip_available or clip_floor >= cfg["high_motion_clip_floor_min"]
        elif candidate_frame_ratio <= cfg["small_target_frame_ratio"]:
            clip_ok = not clip_available or clip_floor >= max(
                cfg["high_motion_clip_floor_min"],
                cfg["clip_floor_min"] - cfg["small_target_clip_floor_relief"],
            )

        return (
            score >= adjusted_threshold
            and anchor_similarity >= adjusted_anchor_min
            and support_score >= adjusted_support_min
            and identity_gap <= adjusted_gap_max
            and clip_ok
        )

    def _update_pending_global(self, pending_global, global_mask, global_bbox, global_embedding, global_metrics):
        """Require a recovery candidate to persist before replacing the tracked identity."""
        cfg = self.recovery["pending_confirmation"]
        if pending_global is None:
            return False, {
                "mask": global_mask,
                "bbox": global_bbox,
                "embedding": global_embedding,
                "metrics": global_metrics,
                "count": 1,
            }

        bbox_match = bbox_iou(global_bbox, pending_global["bbox"]) >= max(self.global_confirm_iou, cfg["bbox_match_floor"])

        if self.disable_reid:
            # Without ReID, just use bbox continuity
            mask_match = global_metrics.get("mask_iou", 0) >= cfg["mask_match_floor"] or global_metrics.get("bbox_iou", 0) >= max(
                self.global_confirm_iou, cfg["bbox_match_floor"]
            )
            if bbox_match and mask_match:
                count = pending_global["count"] + 1
                pending = {
                    "mask": global_mask,
                    "bbox": global_bbox,
                    "embedding": global_embedding,
                    "metrics": global_metrics,
                    "count": count,
                }
                return count >= self.global_confirm_frames, pending
        else:
            embedding_match = self.reid.similarity(global_embedding, pending_global["embedding"]) >= max(
                self.recovery_reid_threshold - cfg["embedding_match_threshold_offset"],
                cfg["embedding_match_threshold_floor"],
            )
            strong_reacquire = (
                global_metrics.get("anchor_similarity", 0.0) >= max(self.recovery_reid_threshold + cfg["strong_reacquire_anchor_offset"], cfg["strong_reacquire_anchor_floor"])
                and global_metrics.get("memory_similarity", 0.0) >= max(self.recovery_reid_threshold + cfg["strong_reacquire_memory_offset"], cfg["strong_reacquire_memory_floor"])
                and global_metrics.get("identity_gap", 1.0) <= cfg["strong_reacquire_identity_gap_max"]
            )
            anchor_match = pending_global["metrics"]["anchor_similarity"] >= max(
                self.recovery_reid_threshold, cfg["anchor_match_floor"]
            ) and global_metrics["anchor_similarity"] >= max(self.recovery_reid_threshold, cfg["anchor_match_floor"])
            if strong_reacquire:
                pending = {
                    "mask": global_mask,
                    "bbox": global_bbox,
                    "embedding": global_embedding,
                    "metrics": global_metrics,
                    "count": self.global_confirm_frames,
                }
                return True, pending
            if bbox_match and embedding_match and anchor_match:
                count = pending_global["count"] + 1
                pending = {
                    "mask": global_mask,
                    "bbox": global_bbox,
                    "embedding": global_embedding,
                    "metrics": global_metrics,
                    "count": count,
                }
                return count >= self.global_confirm_frames, pending

        return False, {
            "mask": global_mask,
            "bbox": global_bbox,
            "embedding": global_embedding,
            "metrics": global_metrics,
            "count": 1,
        }

    def _within_motion_gate(self, global_metrics, previous_bbox):
        """Check whether a recovery candidate moved plausibly relative to the last box."""
        if previous_bbox is None:
            return False

        width = max(1.0, float(previous_bbox[2] - previous_bbox[0]))
        height = max(1.0, float(previous_bbox[3] - previous_bbox[1]))
        base_scale = max(width, height)
        motion_gate = self.global_motion_gate * (0.75 if self._low_res_mode() else 1.0)
        return global_metrics["distance"] <= (motion_gate * base_scale)

    def _low_res_mode(self):
        """Flag configurations where lower resolution needs more conservative switching."""
        return self.image_size is not None and self.image_size <= 512

    def _pose_change_relaxation(self, anchor_similarity, identity_floor, clip_floor, bbox_overlap, mask_overlap, motion_ratio):
        """Return a 0..1 relaxation factor for trusted pose/orientation changes."""
        if self.pose_change_tolerance == "low":
            return 0.0

        overlap_signal = max(float(bbox_overlap), float(mask_overlap))
        overlap_ok = overlap_signal >= 0.10
        slow_motion_ok = motion_ratio <= 0.85
        moderate_motion_ok = motion_ratio <= 1.10
        anchor_strong = anchor_similarity >= max(self.reid_threshold - 0.10, 0.70)
        anchor_moderate = anchor_similarity >= max(self.reid_threshold - 0.18, 0.62)
        identity_strong = identity_floor >= max(self.reid_threshold - 0.14, 0.64)
        identity_moderate = identity_floor >= max(self.reid_threshold - 0.22, 0.56)
        clip_ok = clip_floor is None or clip_floor >= 0.18
        clip_soft = clip_floor is None or clip_floor >= 0.08

        # Gradual in-place rotations often keep anchor identity and local overlap
        # while CLIP/component agreement dips temporarily. Recognize that pattern
        # before the regular penalties push the tracker into unnecessary recovery.
        if overlap_ok and slow_motion_ok and anchor_strong and identity_moderate and clip_soft:
            return 0.60 if self.pose_change_tolerance == "medium" else 0.78
        if overlap_ok and moderate_motion_ok and anchor_moderate and identity_strong and clip_ok:
            return 0.48 if self.pose_change_tolerance == "medium" else 0.66

        strong_signals = 0
        if anchor_strong:
            strong_signals += 1
        if identity_strong:
            strong_signals += 1
        if clip_ok:
            strong_signals += 1
        if overlap_ok:
            strong_signals += 1
        if moderate_motion_ok:
            strong_signals += 1

        if strong_signals < 4:
            return 0.0
        if self.pose_change_tolerance == "medium":
            return 0.5 if strong_signals == 4 else 0.65
        return 0.7 if strong_signals == 4 else 0.85

    def _local_pose_geometry_relaxation(self, bbox_overlap, mask_overlap, area_ratio, motion_ratio):
        """Return a 0..1 relaxation factor for local geometric pose changes."""
        if self.pose_change_tolerance == "low":
            return 0.0

        strong_signals = 0
        if bbox_overlap >= 0.12 or mask_overlap >= 0.10:
            strong_signals += 1
        if bbox_overlap >= 0.22 or mask_overlap >= 0.16:
            strong_signals += 1
        if 0.35 <= area_ratio <= 2.8:
            strong_signals += 1
        if motion_ratio <= 1.25:
            strong_signals += 1

        if strong_signals < 4:
            return 0.0
        if self.pose_change_tolerance == "medium":
            return 0.45 if strong_signals == 4 else 0.60
        return 0.65 if strong_signals == 4 else 0.80

    def _warmup_progress(self, stable_local_frames):
        """Return 0..1 progress through the initial stabilization period."""
        if self.warmup_local_frames <= 0:
            return 1.0
        return min(max(float(stable_local_frames) / float(self.warmup_local_frames), 0.0), 1.0)

    def _bbox_center(self, bbox):
        """Return the integer center point of a bbox."""
        x1, y1, x2, y2 = bbox
        return [int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))]

    @staticmethod
    def _mask_coverage(candidate_mask, trusted_mask):
        """Return how much of the trusted mask is covered by the candidate mask."""
        if candidate_mask is None or trusted_mask is None:
            return 0.0
        trusted_pixels = trusted_mask > 0
        trusted_area = float(np.count_nonzero(trusted_pixels))
        if trusted_area <= 0.0:
            return 0.0
        return float(np.count_nonzero((candidate_mask > 0) & trusted_pixels)) / trusted_area

    def _mask_anchor_point(self, mask, bbox):
        """Choose a stable point inside the current mask to guard against identity switches."""
        if mask is not None:
            ys, xs = np.nonzero(mask > 0)
            if len(xs) > 0:
                center_x = float(xs.mean())
                center_y = float(ys.mean())
                distances = ((xs - center_x) ** 2) + ((ys - center_y) ** 2)
                best_index = int(np.argmin(distances))
                return [int(xs[best_index]), int(ys[best_index])]
        return self._bbox_center(bbox)

    def _reference_update_rate(self, metrics, recovery_mode, anchor=False):
        """Continuously adapt live/anchor references, with slower anchor drift."""
        cfg = self.scoring["reference_update"]
        if metrics is None:
            return 0.0
        if recovery_mode not in {"local", "global-confirmed"}:
            return 0.0

        base_rate = self.reid.update_rate if recovery_mode == "local" else (cfg["global_rate_scale"] * self.reid.update_rate)
        if anchor:
            base_rate *= cfg["anchor_rate_scale"]

        score = metrics.get("score", 0.0)
        identity_floor = metrics.get("identity_floor", 0.0)
        identity_gap = metrics.get("identity_gap", 1.0)
        clip_floor = metrics.get("clip_floor")
        confidence = 1.0
        if score < max(self.reid_threshold, cfg["score_floor"]):
            confidence *= cfg["score_confidence_low"]
        elif score < max(self.reid_threshold + cfg["score_mid_bonus"], cfg["score_mid_floor"]):
            confidence *= cfg["score_confidence_mid"]
        if identity_floor < cfg["identity_floor_low"]:
            confidence *= cfg["identity_confidence_low"]
        elif identity_floor < cfg["identity_floor_mid"]:
            confidence *= cfg["identity_confidence_mid"]
        if identity_gap > cfg["identity_gap_high"]:
            confidence *= cfg["identity_gap_confidence_high"]
        elif identity_gap > cfg["identity_gap_mid"]:
            confidence *= cfg["identity_gap_confidence_mid"]
        if clip_floor is not None:
            if clip_floor < cfg["clip_floor_low"]:
                confidence *= cfg["clip_confidence_low"]
            elif clip_floor < cfg["clip_floor_mid"]:
                confidence *= cfg["clip_confidence_mid"]
        return max(0.0, min(base_rate * confidence, cfg["max_anchor_rate"] if anchor else cfg["max_rate"]))

    def _should_store_memory(self, metrics, recovery_mode):
        """Only store embeddings that look trusted enough to help later recovery."""
        cfg = self.scoring["reference_update"]
        if metrics is None or recovery_mode not in {"local", "global-confirmed"}:
            return False
        if metrics.get("score", 0.0) < max(self.reid_threshold, cfg["memory_score_min"]):
            return False
        if metrics.get("identity_floor", 0.0) < cfg["memory_identity_floor_min"]:
            return False
        if metrics.get("identity_gap", 1.0) > cfg["memory_identity_gap_max"]:
            return False
        return True

    def _append_memory_embedding(self, memory_embeddings, embedding):
        """Append one embedding to the rolling memory bank."""
        if embedding is None:
            return memory_embeddings
        next_memory = list(memory_embeddings or [])
        next_memory.append(embedding)
        if len(next_memory) > self.reid_memory_size:
            next_memory = next_memory[-self.reid_memory_size :]
        return next_memory

    def _initialize_semantic_memory(self, frame, mask, text_prompt):
        """Seed semantic memory from the initial text prompt and first trusted caption."""
        semantic_memory = []
        if text_prompt and not self.disable_reid:
            prompt_embedding = self.reid.encode_text(text_prompt)
            if prompt_embedding is not None:
                semantic_memory.append(
                    {
                        "phrase": text_prompt,
                        "text_embedding": prompt_embedding,
                    }
                )
        initial_entry = self._build_semantic_memory_entry(frame, mask)
        return self._append_semantic_memory(semantic_memory, initial_entry)

    def _build_semantic_memory_entry(self, frame, mask):
        """Create one semantic-memory entry from a trusted tracked mask using BLIP+CLIP."""
        if self.disable_reid or self.text_prompt_ranker is None:
            return None
        phrase = self.text_prompt_ranker.describe_mask(frame, mask)
        if not phrase:
            return None
        text_embedding = self.reid.encode_text(phrase)
        if text_embedding is None:
            return None
        return {
            "phrase": phrase,
            "text_embedding": text_embedding,
        }

    def _append_semantic_memory(self, semantic_memory, entry):
        """Append one BLIP+CLIP semantic memory entry if it is valid and non-duplicate."""
        next_memory = list(semantic_memory or [])
        if entry is None:
            return next_memory
        phrase = entry.get("phrase")
        if phrase:
            normalized_phrase = " ".join(str(phrase).lower().split())
            for existing in next_memory[-3:]:
                existing_phrase = " ".join(str(existing.get("phrase", "")).lower().split())
                if normalized_phrase and normalized_phrase == existing_phrase:
                    return next_memory
        next_memory.append(entry)
        if len(next_memory) > self.reid_memory_size:
            next_memory = next_memory[-self.reid_memory_size :]
        return next_memory

    def _update_area_reference(self, current_reference, bbox):
        """Keep a rolling recent object-size reference instead of trusting frame 1 forever."""
        next_area = max(1.0, float(bbox_area(bbox)))
        if current_reference is None:
            return next_area
        alpha = min(max(self.area_reference_update_rate, 0.0), 1.0)
        return ((1.0 - alpha) * float(current_reference)) + (alpha * next_area)

    def _build_semantic_prompt(self, frame, mask, text_prompt):
        """Build a semantic anchor from the initial caption, optionally fused with user text."""
        if not text_prompt:
            return None
        if self.text_prompt_ranker is None:
            return text_prompt
        initial_caption = self.text_prompt_ranker.describe_mask(frame, mask)
        if text_prompt and initial_caption:
            return f"{text_prompt}. {initial_caption}"
        return text_prompt
