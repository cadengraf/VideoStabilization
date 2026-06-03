"""Core tracker that combines FastSAM proposals with configurable appearance-based ReID."""

import heapq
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
from tracking.text_prompt_ranker import CaptionTextPromptRanker
from ui.video_io import LatestFrameReader, is_live_video_source, open_video, read_capture_frame, resolve_video_source, resize_frame
from utils.mask_geometry import bbox_area, bbox_iou, center_distance, clamp_bbox, mask_iou, mask_to_bbox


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
            "reid_component_weights": tracker_cfg["reid_component_weights"],
            "reid_threshold": tracker_cfg["reid_threshold"],
            "recovery_reid_threshold": tracker_cfg["recovery_reid_threshold"],
            "reid_update_rate": tracker_cfg["reid_update_rate"],
            "reid_memory_size": tracker_cfg["reid_memory_size"],
            "global_recovery_min_stale": tracker_cfg["global_recovery_min_stale"],
            "global_motion_gate": tracker_cfg["global_motion_gate"],
            "global_recovery_stride": tracker_cfg["global_recovery_stride"],
            "temporal_memory_update_interval": tracker_cfg["temporal_memory_update_interval"],
            "temporal_memory_min_continuity": tracker_cfg["temporal_memory_min_continuity"],
            "temporal_memory_min_bbox_iou": tracker_cfg["temporal_memory_min_bbox_iou"],
            "temporal_memory_min_mask_iou": tracker_cfg["temporal_memory_min_mask_iou"],
            "temporal_memory_min_area_ratio": tracker_cfg["temporal_memory_min_area_ratio"],
            "temporal_memory_max_area_ratio": tracker_cfg["temporal_memory_max_area_ratio"],
            "temporal_memory_core_erode_ratio": tracker_cfg["temporal_memory_core_erode_ratio"],
            "temporal_memory_min_core_area_ratio": tracker_cfg["temporal_memory_min_core_area_ratio"],
            "global_recovery_motion_relax_medium": tracker_cfg["global_recovery_motion_relax_medium"],
            "global_recovery_motion_relax_high": tracker_cfg["global_recovery_motion_relax_high"],
            "global_recovery_overlap_relax": tracker_cfg["global_recovery_overlap_relax"],
            "global_recovery_min_anchor_similarity": tracker_cfg["global_recovery_min_anchor_similarity"],
            "global_recovery_min_support_score": tracker_cfg["global_recovery_min_support_score"],
            "global_recovery_max_identity_gap": tracker_cfg["global_recovery_max_identity_gap"],
            "global_recovery_max_identity_gap_high_motion": tracker_cfg["global_recovery_max_identity_gap_high_motion"],
            "disable_reid": runtime_cfg["disable_reid"],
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
        reid_component_weights=None,
        reid_threshold=0.5,
        recovery_reid_threshold=0.6,
        reid_update_rate=0.1,
        global_recovery_min_stale=2,
        global_motion_gate=2.5,
        global_recovery_stride=2,
        temporal_memory_update_interval=18,
        temporal_memory_min_continuity=0.45,
        temporal_memory_min_bbox_iou=0.50,
        temporal_memory_min_mask_iou=0.35,
        temporal_memory_min_area_ratio=0.70,
        temporal_memory_max_area_ratio=1.35,
        temporal_memory_core_erode_ratio=0.04,
        temporal_memory_min_core_area_ratio=0.35,
        global_recovery_motion_relax_medium=0.02,
        global_recovery_motion_relax_high=0.05,
        global_recovery_overlap_relax=0.03,
        global_recovery_min_anchor_similarity=0.48,
        global_recovery_min_support_score=0.2,
        global_recovery_max_identity_gap=0.12,
        global_recovery_max_identity_gap_high_motion=0.08,
        warmup_local_frames=4,
        local_motion_gate=1.15,
        area_reference_update_rate=0.2,
        reid_memory_size=20,
        disable_reid=False,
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
        self.disable_reid = bool(disable_reid)
        self.live_drop_stale_frames = bool(live_drop_stale_frames)
        self.live_max_grab_frames = max(1, int(live_max_grab_frames))
        self.reid = (
            None
            if self.disable_reid
            else CombinedEmbeddingService(
                model_name=reid_model_name,
                update_rate=reid_update_rate,
                component_weights=reid_component_weights,
                appearance_load_mode=self.loading["reid_appearance"],
            )
        )
        self.bbox_margin = bbox_margin
        self.max_missed_frames = max_missed_frames
        self.max_missed_seconds = None if max_missed_seconds is None else max(0.1, float(max_missed_seconds))
        self.reid_threshold = float(reid_threshold)
        self.recovery_reid_threshold = float(recovery_reid_threshold)
        self.global_recovery_min_stale = max(1, int(global_recovery_min_stale))
        self.global_motion_gate = float(global_motion_gate)
        self.global_recovery_stride = max(1, int(global_recovery_stride))
        self.temporal_memory_update_interval = max(0, int(temporal_memory_update_interval))
        self.temporal_memory_min_continuity = float(temporal_memory_min_continuity)
        self.temporal_memory_min_bbox_iou = float(temporal_memory_min_bbox_iou)
        self.temporal_memory_min_mask_iou = float(temporal_memory_min_mask_iou)
        self.temporal_memory_min_area_ratio = float(temporal_memory_min_area_ratio)
        self.temporal_memory_max_area_ratio = float(temporal_memory_max_area_ratio)
        self.temporal_memory_core_erode_ratio = max(0.0, float(temporal_memory_core_erode_ratio))
        self.temporal_memory_min_core_area_ratio = max(0.0, float(temporal_memory_min_core_area_ratio))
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

    def runtime_status(self, probe_reid=False):
        """Report tracker/runtime state useful for debugging embedding availability."""
        status = {
            "disable_reid": self.disable_reid,
            "image_size": self.image_size,
            "segmentation_backend": self.segmentation_backend,
            "text_prompt_ranker_loaded": self.text_prompt_ranker is not None,
        }
        tracking_status = getattr(self.tracking_segmentor, "runtime_status", None)
        if callable(tracking_status):
            status["tracking_segmentor"] = tracking_status()
        if self.reid is not None:
            status["reid"] = self.reid.runtime_status()
        else:
            status["reid"] = None
        _ = probe_reid
        return status

    def _embedding_debug_summary(self, embedding):
        """Return a compact summary of which embedding components are present."""
        if embedding is None:
            return {
                "appearance_present": False,
                "color_present": False,
            }
        return {
            "appearance_present": embedding.get("appearance") is not None,
            "color_present": embedding.get("color") is not None,
        }

    def _read_initial_source_frame(self, video_path):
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
            return source, resize_frame(frame, max_dim=self.image_size), fps

        source, capture = open_video(video_path)
        try:
            ok, frame = capture.read()
            fps = capture.get(5)
        finally:
            capture.release()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read first frame from '{source}'")
        return source, resize_frame(frame, max_dim=self.image_size), fps

    def track(self, video_path, point=None, bbox=None, text_prompt=None):
        """Yield tracking results for each frame from a file, camera, or stream source."""
        prompt_count = sum(prompt is not None for prompt in (point, bbox, text_prompt))
        if prompt_count != 1:
            raise ValueError("Provide exactly one of point, bbox, or text_prompt.")
        prompt_mode = "point" if point is not None else ("bbox" if bbox is not None else "text")

        source, first_frame, fps = self._read_initial_source_frame(video_path)

        current_mask = self._initialize_mask(first_frame, point=point, bbox=bbox, text_prompt=text_prompt)
        if current_mask is None:
            raise RuntimeError("Failed to initialize a mask from the provided prompt.")

        current_bbox = mask_to_bbox(current_mask)
        if current_bbox is None:
            raise RuntimeError("Failed to derive an initial bounding box from the mask.")

        if self.disable_reid:
            yield from self._track_disable_reid_strict(
                video_path,
                source,
                first_frame,
                current_mask,
                current_bbox,
                fps,
            )
            return

        current_embedding = self.reid.encode_mask(first_frame, current_mask)
        if current_embedding is None:
            raise RuntimeError("Failed to compute the initial appearance embedding for the selected object.")
        initial_embedding = current_embedding
        embedding_memory = [current_embedding]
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
            initial_area_reference=initial_area_reference,
            recent_area_reference=recent_area_reference,
            prompt_mode=prompt_mode,
            tracking_point=tracking_point,
            text_prompt=text_prompt,
            fps=fps,
        )

    def _iter_tracking_results(self, video_path):
        """Yield FastSAM tracking results directly from the source stream."""
        resolved_source, tracker_source = resolve_video_source(video_path)
        if self.live_drop_stale_frames and is_live_video_source(resolved_source):
            yield from self._iter_live_fastsam_tracking_results(tracker_source)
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
                    result.orig_img = resize_frame(result.orig_img, max_dim=self.image_size)
                yield result
        finally:
            close_stream = getattr(stream, "close", None)
            if callable(close_stream):
                close_stream()

    def _iter_live_fastsam_tracking_results(self, tracker_source):
        """Run FastSAM tracking from an OpenCV live source so stale frames can be dropped."""
        reader = LatestFrameReader(tracker_source)
        try:
            while True:
                ok, frame = reader.read(timeout=3.0)
                if not ok or frame is None:
                    break
                frame = resize_frame(frame, max_dim=self.image_size)
                results = self.tracking_segmentor._run_track_model(
                    frame,
                    persist=True,
                    conf=self.local_tracking["track_confidence"],
                )
                for result in results:
                    if getattr(result, "orig_img", None) is not None:
                        result.orig_img = resize_frame(result.orig_img, max_dim=self.image_size)
                    yield result
        finally:
            reader.release()

    def _iter_local_tracking_candidates(self, video_path, initial_frame, initial_mask):
        """Yield frame/candidate pairs from the configured local tracking backend."""
        if self.segmentation_backend == "fastsam":
            for result in self._iter_tracking_results(video_path):
                yield result.orig_img, self._extract_tracked_mask_candidates(result)
            return

        self.tracking_segmentor.reset(initial_frame, initial_mask)
        _resolved_source, tracker_source = resolve_video_source(video_path)
        if self.live_drop_stale_frames and is_live_video_source(_resolved_source):
            reader = LatestFrameReader(tracker_source)
            try:
                while True:
                    ok, frame = reader.read(timeout=3.0)
                    if not ok or frame is None:
                        break
                    frame = resize_frame(frame, max_dim=self.image_size)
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
                frame = resize_frame(frame, max_dim=self.image_size)
                yield frame, self.tracking_segmentor.track(frame)
        finally:
            capture.release()

    def _track_disable_reid_strict(self, video_path, source, first_frame, initial_mask, initial_bbox, fps):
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
            "source": Path(source),
            "debug": None,
        }

        selected_track_id = None
        frame_index = 1

        for frame, candidates in self._iter_local_tracking_candidates(video_path, first_frame, initial_mask):
            frame_candidates = self._candidates_with_bboxes(candidates)
            if not frame_candidates:
                break

            if selected_track_id is None:
                best = None
                best_score = None
                for track_id, mask, candidate_bbox in frame_candidates:
                    if track_id is None:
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
                matched_track = self._candidate_for_track_id(frame_candidates, selected_track_id)
                matched_mask = None if matched_track is None else matched_track[1]
                matched_bbox = None if matched_track is None else matched_track[2]
                if matched_mask is None or matched_bbox is None:
                    break

            frame_index += 1
            yield {
                "frame_index": frame_index,
                "frame": frame,
                "mask": matched_mask,
                "bbox": clamp_bbox(matched_bbox, frame.shape),
                "missed_frames": 0,
                "reid_score": 1.0,
                "recovery_mode": "local",
                "fps": fps,
                "source": Path(source),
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
        initial_area_reference,
        recent_area_reference,
        prompt_mode,
        tracking_point,
        text_prompt,
        fps,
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
            "source": Path(source),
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
            nonlocal recent_area_reference, tracking_point
            nonlocal stable_local_frames, selected_track_id, frame_index

            if recovery_masks is None or len(recovery_masks) == 0:
                return False

            global_mask, global_embedding, global_metrics = self._choose_best_mask(
                frame,
                recovery_masks,
                reference_embedding=current_embedding,
                anchor_embedding=initial_embedding,
                memory_embeddings=embedding_memory,
                recent_area_reference=recent_area_reference,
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

            recent_area_reference = self._update_area_reference(recent_area_reference, current_bbox)
            stable_local_frames = 0
            selected_track_id = None
            tracking_point = self._mask_anchor_point(current_mask, current_bbox)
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
                "source": Path(source),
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
                "source": Path(source),
                "debug": debug_payload,
            }

        def stale_timed_out():
            if self.max_missed_seconds is not None and stale_started_at is not None:
                if (time.perf_counter() - stale_started_at) >= self.max_missed_seconds:
                    return True
            return missed_frames >= self.max_missed_frames

        for frame, candidates in self._iter_local_tracking_candidates(video_path, first_frame, initial_mask):
            frame_candidates = self._candidates_with_bboxes(candidates)
            local_debug = None
            if self.debug and frame_candidates:
                candidate_masks = [mask for _track_id, mask, _bbox in frame_candidates]
                candidate_bboxes = [bbox for _track_id, _mask, bbox in frame_candidates]
                self._choose_best_mask_spatial_only(
                    candidate_masks,
                    recent_area_reference=recent_area_reference,
                    previous_mask=current_mask,
                    previous_bbox=current_bbox,
                    candidate_context="local",
                    mask_bboxes=candidate_bboxes,
                )
                local_debug = self._last_candidate_debug("local")

            if missed_frames > 0:
                recovery_masks = self.everything_segmentor.segment(frame)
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

            if not frame_candidates:
                recovery_masks = self.everything_segmentor.segment(frame)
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
                for track_id, mask, candidate_bbox in frame_candidates:
                    if track_id is None:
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
                    recovery_masks = self.everything_segmentor.segment(frame)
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
                local_target_plausible = True
                local_threshold = 0.0
            else:
                matched_track = self._candidate_for_track_id(frame_candidates, selected_track_id)
                matched_mask = None if matched_track is None else matched_track[1]
                matched_bbox = None if matched_track is None else matched_track[2]

                if matched_mask is None or matched_bbox is None:
                    recovery_masks = self.everything_segmentor.segment(frame)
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
                temporal_memory_due = (
                    self.temporal_memory_update_interval > 0
                    and stable_local_frames > 0
                    and stable_local_frames % self.temporal_memory_update_interval == 0
                )
                local_continuity_metrics = {
                    "score": continuity["continuity_score"],
                    "bbox_iou": continuity["bbox_iou"],
                    "mask_iou": continuity["mask_iou"],
                    "area_ratio": continuity["area_ratio"],
                    "distance": continuity["distance"],
                    "motion_ratio": continuity["motion_ratio"],
                }
                if temporal_memory_due:
                    memory_mask = self._temporal_memory_mask(matched_mask, continuity)
                    memory_embedding = None if memory_mask is None else self.reid.encode_mask(frame, memory_mask)
                    if memory_embedding is None or not self._temporal_memory_embedding_ok(
                        memory_embedding,
                        current_embedding,
                        initial_embedding,
                        embedding_memory,
                    ):
                        recovery_masks = self.everything_segmentor.segment(frame)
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
                    next_embedding = memory_embedding
                    local_continuity_metrics.update(
                        {
                            "score": 1.0,
                            "identity_floor": 1.0,
                            "identity_gap": 0.0,
                        }
                    )
                local_target_plausible = True
                recovery_score = continuity["continuity_score"]
                next_metrics = dict(local_continuity_metrics)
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
            if recovery_mode in {"local", "global-confirmed"}:
                recent_area_reference = self._update_area_reference(recent_area_reference, current_bbox)
            if recovery_mode == "local":
                stable_local_frames += 1
            else:
                stable_local_frames = 0
            tracking_point = self._mask_anchor_point(current_mask, current_bbox)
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
                "source": Path(source),
                "debug": debug_payload,
            }

    def _initialize_mask(self, frame, point=None, bbox=None, text_prompt=None):
        """Create the first object mask from exactly one user-provided prompt type."""
        if point is not None:
            return self._initialize_point_mask(frame, point)
        if bbox is not None:
            return self._initialize_bbox_mask(frame, bbox)
        else:
            text_prompt_ranker = self._get_text_prompt_ranker()
            masks = []
            masks.extend(self.text_segmentor.segment(frame, text_prompt))
            masks.extend(self.everything_segmentor.segment(frame))
            masks = self._unique_masks_by_bbox(masks)
            masks = text_prompt_ranker.filter_scene_like_masks(frame, masks)
            masks = text_prompt_ranker.rerank_masks(frame, masks, text_prompt, score_all=True, semantic_only=True)
            masks = masks[:4]

        if len(masks) == 0:
            return None
        return masks[0]

    def _get_text_prompt_ranker(self):
        """Create CLIP/BLIP rankers only for text-prompt mask selection."""
        if self.text_prompt_ranker is None:
            self.text_prompt_ranker = CaptionTextPromptRanker(
                device="cuda" if torch.cuda.is_available() else "cpu",
                clip_load_mode=self.loading["clip"],
                blip_caption_load_mode=self.loading["blip_caption"],
                blip_itm_load_mode=self.loading["blip_itm"],
            )
        return self.text_prompt_ranker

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

    @staticmethod
    def _candidate_bbox(candidate):
        """Return a cached bbox from a candidate tuple, computing only as a fallback."""
        if len(candidate) >= 3:
            return candidate[2]
        return mask_to_bbox(candidate[1])

    def _candidates_with_bboxes(self, candidates):
        """Attach bboxes to candidate masks once for this frame."""
        if not candidates:
            return []
        boxed = []
        for candidate in candidates:
            if len(candidate) >= 3:
                track_id, mask, candidate_bbox = candidate[:3]
            else:
                track_id, mask = candidate[:2]
                candidate_bbox = mask_to_bbox(mask)
            if candidate_bbox is None:
                continue
            boxed.append((track_id, mask, candidate_bbox))
        return boxed

    def _candidate_for_track_id(self, candidates, track_id):
        """Return one tracked candidate for an active FastSAM ID."""
        if track_id is None:
            return None
        for candidate in candidates:
            candidate_track_id = candidate[0]
            if candidate_track_id == track_id:
                return candidate
        return None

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
        recent_area_reference=None,
        previous_mask=None,
        previous_bbox=None,
        stable_local_frames=0,
        tracking_point=None,
        candidate_context="local",
    ):
        """Score candidate masks with appearance first, then continuity cues."""
        score_cfg = self.scoring["candidate"]
        # Use simpler scoring when ReID is disabled
        if self.disable_reid:
            return self._choose_best_mask_spatial_only(
                masks,
                recent_area_reference,
                previous_mask,
                previous_bbox,
            )

        candidates = []
        valid_masks = []
        valid_bboxes = []

        for mask in masks:
            candidate_bbox = mask_to_bbox(mask)
            if candidate_bbox is None:
                continue
            valid_masks.append(mask)
            valid_bboxes.append(candidate_bbox)

        candidate_embeddings = self.reid.encode_masks(frame, valid_masks)
        for mask, candidate_bbox, candidate_embedding in zip(valid_masks, valid_bboxes, candidate_embeddings):
            if candidate_embedding is None:
                continue

            live_components = self.reid.compare_embeddings(candidate_embedding, reference_embedding)
            anchor_components = self.reid.compare_embeddings(candidate_embedding, anchor_embedding)
            memory_summary = self._memory_similarity_summary(candidate_embedding, memory_embeddings)
            live_similarity = live_components["overall"]
            anchor_similarity = anchor_components["overall"]
            memory_similarity = memory_summary["overall"]
            memory_appearance = memory_summary["appearance"]
            color_floor = min(live_components["color"], anchor_components["color"])
            component_floor = min(live_components["appearance"], anchor_components["appearance"])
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
            score += score_cfg["identity_floor_bonus"] * identity_floor
            score -= score_cfg["identity_gap_penalty"] * identity_gap
            if memory_appearance > 0.0:
                score += score_cfg["memory_appearance_bonus"] * memory_appearance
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
                    candidate_bbox_iou,
                    candidate_mask_iou,
                    motion_ratio,
                )
                if candidate_context != "global":
                    if (
                        anchor_similarity >= score_cfg["local_anchor_bonus_anchor"]
                        and live_similarity >= score_cfg["local_anchor_bonus_live"]
                    ):
                        score += score_cfg["local_anchor_bonus"]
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
                "identity_floor": identity_floor,
                "identity_gap": identity_gap,
                "component_floor": component_floor,
                "color_floor": color_floor,
                "memory_appearance_similarity": memory_appearance,
                "live_color_similarity": live_components["color"],
                "anchor_color_similarity": anchor_components["color"],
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

        best_score, best_mask, best_embedding, best_metrics = candidates[0]
        best_metrics["score"] = best_score
        return best_mask, best_embedding, best_metrics

    def _store_candidate_debug(self, context, candidates):
        """Capture candidate metrics for later offline debugging."""
        if not self.debug:
            return
        rows = []
        for score, _mask, _embedding, metrics in candidates[: self.debug_top_k]:
            candidate_bbox = metrics.get("candidate_bbox")
            rows.append(
                {
                    "score": round(float(score), 4),
                    "score_mode": metrics.get("score_mode", "reid"),
                    "live": round(float(metrics.get("live_similarity", 0.0)), 4),
                    "anchor": round(float(metrics.get("anchor_similarity", 0.0)), 4),
                    "memory": round(float(metrics.get("memory_similarity", 0.0)), 4),
                    "identity_floor": round(float(metrics.get("identity_floor", 0.0)), 4),
                    "identity_gap": round(float(metrics.get("identity_gap", 0.0)), 4),
                    "component_floor": round(float(metrics.get("component_floor", 0.0)), 4),
                    "color_floor": round(float(metrics.get("color_floor", 0.0)), 4),
                    "memory_appearance": round(float(metrics.get("memory_appearance_similarity", 0.0)), 4),
                    "live_color": round(float(metrics.get("live_color_similarity", 0.0)), 4),
                    "anchor_color": round(float(metrics.get("anchor_color_similarity", 0.0)), 4),
                    "bbox_iou": round(float(metrics.get("bbox_iou", 0.0)), 4),
                    "mask_iou": round(float(metrics.get("mask_iou", 0.0)), 4),
                    "area_ratio": round(float(metrics.get("area_ratio", 0.0)), 4),
                    "distance": round(float(metrics.get("distance", 0.0)), 4),
                    "motion_ratio": round(float(metrics.get("motion_ratio", 0.0)), 4),
                    "trusted": int(metrics.get("trusted_continuity_candidate", 0.0) >= 1.0),
                    "frame_area_ratio": round(float(metrics.get("frame_area_ratio", 0.0)), 4),
                    "initial_area_ratio": round(float(metrics.get("initial_area_ratio", 0.0)), 4),
                    "recent_area_ratio": round(float(metrics.get("recent_area_ratio", 0.0)), 4),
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
                "appearance": 0.0,
            }

        component_weights = getattr(self.reid, "component_weights", None) or {
            "appearance": 0.90,
            "clip": 0.0,
            "color": 0.05,
        }
        comparisons = [
            {
                "overall": 0.0,
                "appearance": 0.0,
                "color": 0.0,
                "_weighted": 0.0,
                "_total_weight": 0.0,
            }
            for _embedding in memory_embeddings
        ]
        for key, weight in component_weights.items():
            if weight <= 0.0:
                continue
            candidate_value = candidate_embedding.get(key)
            if candidate_value is None:
                continue
            values = []
            indexes = []
            for index, memory_embedding in enumerate(memory_embeddings):
                memory_value = memory_embedding.get(key)
                if memory_value is None:
                    continue
                if memory_value.device != candidate_value.device:
                    memory_value = memory_value.to(candidate_value.device)
                values.append(memory_value)
                indexes.append(index)
            if not values:
                continue
            bank = torch.stack(values, dim=0)
            scores = torch.clamp(torch.mv(bank, candidate_value), -1.0, 1.0)
            for index, score in zip(indexes, scores):
                score_value = float(score)
                comparisons[index][key] = score_value
                comparisons[index]["_weighted"] += weight * score_value
                comparisons[index]["_total_weight"] += weight
        for comparison in comparisons:
            comparison["overall"] = comparison["_weighted"] / max(comparison["_total_weight"], 1e-8)
        if not comparisons:
            return {"overall": 0.0, "appearance": 0.0}

        top_matches = heapq.nlargest(min(3, len(comparisons)), comparisons, key=lambda item: item["overall"])
        return {
            "overall": max(item["overall"] for item in top_matches),
            "appearance": max(item["appearance"] for item in top_matches),
        }

    def _choose_best_mask_spatial_only(
        self,
        masks,
        recent_area_reference=None,
        previous_mask=None,
        previous_bbox=None,
        candidate_context="local",
        mask_bboxes=None,
    ):
        """Score candidate masks using only spatial/IoU metrics when ReID is disabled."""
        spatial_cfg = self.scoring["spatial_only"]
        candidates = []

        for index, mask in enumerate(masks):
            candidate_bbox = None if mask_bboxes is None else mask_bboxes[index]
            if candidate_bbox is None:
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
                "color_floor": 0.0,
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
        component_floor = 0.0 if local_metrics is None else local_metrics.get("component_floor", 0.0)
        identity_gap = 0.0 if local_metrics is None else local_metrics.get("identity_gap", 0.0)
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
        if component_floor < cfg["component_floor_low"]:
            threshold += cfg["component_penalty_low"] * (1.0 - (0.55 * pose_relax))
        if identity_gap > cfg["identity_gap_high"]:
            threshold += cfg["identity_gap_penalty_high"]
        elif identity_gap > cfg["identity_gap_mid"]:
            threshold += cfg["identity_gap_penalty_mid"]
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

    def _temporal_memory_mask(self, candidate_mask, continuity):
        """Return a conservative object-core mask for temporal memory, or None if unsafe."""
        if candidate_mask is None or continuity is None:
            return None
        if continuity.get("continuity_score", 0.0) < self.temporal_memory_min_continuity:
            return None
        if (
            continuity.get("bbox_iou", 0.0) < self.temporal_memory_min_bbox_iou
            and continuity.get("mask_iou", 0.0) < self.temporal_memory_min_mask_iou
        ):
            return None
        area_ratio = continuity.get("area_ratio", 1.0)
        if area_ratio < self.temporal_memory_min_area_ratio or area_ratio > self.temporal_memory_max_area_ratio:
            return None

        mask_u8 = (candidate_mask > 0).astype(np.uint8)
        original_area = int(np.count_nonzero(mask_u8))
        if original_area <= 0:
            return None

        bbox = continuity.get("bbox") or mask_to_bbox(mask_u8)
        if bbox is None:
            return None
        width = max(1, int(bbox[2] - bbox[0]))
        height = max(1, int(bbox[3] - bbox[1]))
        radius = int(round(min(width, height) * self.temporal_memory_core_erode_ratio))
        if radius <= 0:
            return mask_u8.astype(bool)

        kernel_size = max(3, (2 * radius) + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        core = cv2.erode(mask_u8, kernel, iterations=1)
        core_area = int(np.count_nonzero(core))
        if core_area <= 0:
            return None
        if (float(core_area) / float(original_area)) < self.temporal_memory_min_core_area_ratio:
            return None
        return core.astype(bool)

    def _temporal_memory_embedding_ok(self, candidate_embedding, current_embedding, initial_embedding, memory_embeddings):
        """Return true when a periodic local embedding still matches the tracked identity."""
        live_similarity = self.reid.similarity(candidate_embedding, current_embedding)
        anchor_similarity = self.reid.similarity(candidate_embedding, initial_embedding)
        memory_similarity = self._memory_similarity_summary(candidate_embedding, memory_embeddings)["overall"]
        support = max(live_similarity, anchor_similarity, memory_similarity)
        identity_floor = min(live_similarity, anchor_similarity)
        identity_gap = abs(live_similarity - anchor_similarity)
        return (
            support >= max(self.reid_threshold - 0.08, 0.50)
            and identity_floor >= max(self.reid_threshold - 0.18, 0.44)
            and identity_gap <= 0.30
        )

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
        support_score = max(live_similarity, memory_similarity)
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

        return (
            score >= adjusted_threshold
            and anchor_similarity >= adjusted_anchor_min
            and support_score >= adjusted_support_min
            and identity_gap <= adjusted_gap_max
        )

    def _low_res_mode(self):
        """Flag configurations where lower resolution needs more conservative switching."""
        return self.image_size is not None and self.image_size <= 512

    def _pose_change_relaxation(self, anchor_similarity, identity_floor, bbox_overlap, mask_overlap, motion_ratio):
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

        # Gradual in-place rotations often keep anchor identity and local overlap
        # while component agreement dips temporarily. Recognize that pattern
        # before the regular penalties push the tracker into unnecessary recovery.
        if overlap_ok and slow_motion_ok and anchor_strong and identity_moderate:
            return 0.60 if self.pose_change_tolerance == "medium" else 0.78
        if overlap_ok and moderate_motion_ok and anchor_moderate and identity_strong:
            return 0.48 if self.pose_change_tolerance == "medium" else 0.66

        strong_signals = 0
        if anchor_strong:
            strong_signals += 1
        if identity_strong:
            strong_signals += 1
        if overlap_ok:
            strong_signals += 1
        if moderate_motion_ok:
            strong_signals += 1

        if strong_signals < 3:
            return 0.0
        if self.pose_change_tolerance == "medium":
            return 0.5 if strong_signals == 3 else 0.65
        return 0.7 if strong_signals == 3 else 0.85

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

    def _update_area_reference(self, current_reference, bbox):
        """Keep a rolling recent object-size reference instead of trusting frame 1 forever."""
        next_area = max(1.0, float(bbox_area(bbox)))
        if current_reference is None:
            return next_area
        alpha = min(max(self.area_reference_update_rate, 0.0), 1.0)
        return ((1.0 - alpha) * float(current_reference)) + (alpha * next_area)
