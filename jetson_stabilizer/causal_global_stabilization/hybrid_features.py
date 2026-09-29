"""One global estimator built from classical tracks and learned XFeat anchors."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np

from ..config import ForegroundConfig, StabilizerConfig
from .foreground_guard import ForegroundGuardedEstimator
from .feature_motion import FeatureCorrespondences, GridMotionEstimator, MotionEstimate


def _preload_python_cuda_runtime() -> None:
    """Expose pip-installed NVIDIA libraries to the bundled ORT provider.

    xfeat-flow's desktop wheel carries ONNX Runtime itself, while NVIDIA's
    cuDNN wheel places its shared objects in a separate namespace package.
    Loading their stable SONAMEs globally lets the provider resolve them
    without requiring users to construct an LD_LIBRARY_PATH. Jetson does not
    install these wheels and simply skips this helper before using TensorRT.
    """
    relative_libraries = (
        ("nvidia", "cuda_runtime", "lib", "libcudart.so.12"),
        ("nvidia", "cublas", "lib", "libcublasLt.so.12"),
        ("nvidia", "cublas", "lib", "libcublas.so.12"),
        ("nvidia", "cudnn", "lib", "libcudnn.so.9"),
    )
    for parts in relative_libraries:
        for entry in sys.path:
            candidate = Path(entry, *parts)
            if not candidate.is_file():
                continue
            ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            break


@dataclass(frozen=True)
class LearnedCorrespondences:
    source: np.ndarray
    destination: np.ndarray
    extraction_ms: float
    matching_ms: float
    backend: str = "disabled"

    @property
    def count(self) -> int:
        return int(len(self.source))


class XFeatAnchorSource:
    """Produce spatially balanced adjacent-frame XFeat correspondences."""

    def __init__(self, config: StabilizerConfig) -> None:
        self.config = config.hybrid
        self.grid_rows = config.motion.grid_rows
        self.grid_columns = config.motion.grid_cols
        _preload_python_cuda_runtime()
        try:
            module = import_module("xfeat_flow")
        except ImportError as error:
            raise RuntimeError(
                "Hybrid mode requires the xfeat-flow Python package. Install the "
                "GPU build from the xfeat-flow checkout before enabling hybrid mode."
            ) from error

        xfeat_config = module.XFeatConfig()
        if self.config.model_path:
            xfeat_config.model_path = str(
                Path(self.config.model_path).expanduser().resolve()
            )
        xfeat_config.device = {
            "auto": module.Device.Automatic,
            "cpu": module.Device.Cpu,
            "cuda": module.Device.Cuda,
        }[self.config.device]
        xfeat_config.strict_device = self.config.strict_device
        xfeat_config.gpu_index = self.config.gpu_index
        xfeat_config.top_k = self.config.top_k
        xfeat_config.detection_threshold = self.config.detection_threshold
        self.extractor = module.XFeat(xfeat_config)
        self._cached_image: Optional[np.ndarray] = None
        self._cached_features: object | None = None

    def reset(self) -> None:
        self._cached_image = None
        self._cached_features = None

    def match_pair(
        self,
        previous: np.ndarray,
        current: np.ndarray,
    ) -> LearnedCorrespondences:
        extraction_start = perf_counter()
        if self._cached_image is previous and self._cached_features is not None:
            previous_features = self._cached_features
        else:
            previous_features = self.extractor.extract(previous)
        current_features = self.extractor.extract(current)
        self._cached_image = current
        self._cached_features = current_features
        extraction_ms = (perf_counter() - extraction_start) * 1000.0

        matching_start = perf_counter()
        matches = self.extractor.match_mnn(
            previous_features,
            current_features,
            self.config.minimum_similarity,
        )
        matching_ms = (perf_counter() - matching_start) * 1000.0
        source = np.asarray(matches.points0, dtype=np.float32).reshape(-1, 2)
        destination = np.asarray(matches.points1, dtype=np.float32).reshape(-1, 2)
        confidence = np.asarray(matches.confidence, dtype=np.float32)
        source, destination = self._select(
            source,
            destination,
            confidence,
            previous.shape,
        )
        return LearnedCorrespondences(
            source,
            destination,
            extraction_ms,
            matching_ms,
            backend=str(self.extractor.backend_name),
        )

    def _select(
        self,
        source: np.ndarray,
        destination: np.ndarray,
        confidence: np.ndarray,
        shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(source) == 0:
            return source, destination
        finite = np.all(np.isfinite(source), axis=1) & np.all(
            np.isfinite(destination), axis=1
        )
        source = source[finite]
        destination = destination[finite]
        confidence = (
            confidence[finite]
            if len(confidence) == len(finite)
            else np.ones(len(source), dtype=np.float32)
        )
        order = np.argsort(-confidence, kind="stable")
        height, width = shape
        rows = self.grid_rows
        columns = self.grid_columns
        cell_counts: dict[tuple[int, int], int] = {}
        selected: list[int] = []
        for index in order:
            x, y = source[index]
            column = min(columns - 1, max(0, int(x * columns / width)))
            row = min(rows - 1, max(0, int(y * rows / height)))
            cell = (row, column)
            if cell_counts.get(cell, 0) >= self.config.maximum_matches_per_cell:
                continue
            selected.append(int(index))
            cell_counts[cell] = cell_counts.get(cell, 0) + 1
            if len(selected) >= self.config.maximum_matches:
                break
        return source[selected], destination[selected]


class _HybridCorrespondenceMixin:
    """Fuse continuous learned and classical correspondences before one fit."""

    _learned_source: XFeatAnchorSource

    def _initialize_hybrid(self, config: StabilizerConfig) -> None:
        self._learned_source = XFeatAnchorSource(config)

    @property
    def learned_backend(self) -> str:
        return str(self._learned_source.extractor.backend_name)

    def reset_hybrid(self) -> None:
        self._learned_source.reset()

    def _estimate_features(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        previous_points: Optional[np.ndarray],
        frame_size: tuple[int, int],
    ) -> MotionEstimate:
        tracking_start = perf_counter()
        classical, classical_failure = self._track_features(
            previous,
            current,
            previous_points,
            allow_partial=True,
        )
        tracking_ms = (perf_counter() - tracking_start) * 1000.0
        learned = self._learned_source.match_pair(previous, current)
        merged = self._merge_correspondences(classical, learned)
        if merged is None:
            return self._attach_hybrid_telemetry(
                classical_failure,
                tracking_ms,
                0.0,
                learned,
                used=False,
            )

        model_start = perf_counter()
        used = merged.learned_tracks > 0
        estimate = self._fit_correspondences(
            merged,
            previous.shape,
            frame_size,
            method="hybrid" if used else "features",
        )
        model_fit_ms = (perf_counter() - model_start) * 1000.0
        return self._attach_hybrid_telemetry(
            estimate,
            tracking_ms,
            model_fit_ms,
            learned,
            used=used,
        )

    @staticmethod
    def _attach_hybrid_telemetry(
        estimate: MotionEstimate,
        tracking_ms: float,
        model_fit_ms: float,
        learned: LearnedCorrespondences,
        *,
        used: bool,
    ) -> MotionEstimate:
        estimate.feature_tracking_ms = tracking_ms
        estimate.model_fit_ms = model_fit_ms
        estimate.learned_extraction_ms = learned.extraction_ms
        estimate.learned_matching_ms = learned.matching_ms
        estimate.tracking_model_ms = (
            tracking_ms
            + model_fit_ms
            + learned.extraction_ms
            + learned.matching_ms
        )
        estimate.learned_used = used
        return estimate

    def _merge_correspondences(
        self,
        classical: Optional[FeatureCorrespondences],
        learned: LearnedCorrespondences,
    ) -> Optional[FeatureCorrespondences]:
        learned_source = learned.source
        learned_destination = learned.destination
        if learned.count < self._learned_source.config.minimum_matches:
            learned_source = np.empty((0, 2), dtype=np.float32)
            learned_destination = np.empty((0, 2), dtype=np.float32)

        if classical is None and len(learned_source) == 0:
            return None
        if classical is None:
            return FeatureCorrespondences(
                learned_source,
                learned_destination,
                learned_tracks=len(learned_source),
            )
        if len(learned_source) == 0:
            return classical

        learned_source, learned_destination = self._locally_consistent(
            classical,
            learned_source,
            learned_destination,
        )
        if len(learned_source) < self._learned_source.config.minimum_matches:
            return classical

        radius = self._learned_source.config.deduplication_radius
        if radius > 0 and len(classical.source):
            source_delta = learned_source[:, None, :] - classical.source[None, :, :]
            destination_delta = (
                learned_destination[:, None, :] - classical.destination[None, :, :]
            )
            source_near = np.linalg.norm(source_delta, axis=2) <= radius
            destination_near = np.linalg.norm(destination_delta, axis=2) <= radius
            novel = ~np.any(source_near & destination_near, axis=1)
            learned_source = learned_source[novel]
            learned_destination = learned_destination[novel]
        if len(learned_source) < self._learned_source.config.minimum_matches:
            return classical
        return FeatureCorrespondences(
            source=np.vstack((classical.source, learned_source)),
            destination=np.vstack((classical.destination, learned_destination)),
            fb_error=classical.fb_error,
            classical_tracks=classical.classical_tracks,
            learned_tracks=len(learned_source),
        )

    def _locally_consistent(
        self,
        classical: FeatureCorrespondences,
        learned_source: np.ndarray,
        learned_destination: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reject a learned match only when nearby LK tracks contradict it."""
        config = self._learned_source.config
        if not len(classical.source) or config.local_consistency_radius <= 0:
            return learned_source, learned_destination
        source_distance = np.linalg.norm(
            learned_source[:, None, :] - classical.source[None, :, :],
            axis=2,
        )
        classical_displacement = classical.destination - classical.source
        learned_displacement = learned_destination - learned_source
        keep = np.ones(len(learned_source), dtype=bool)
        for index, distances in enumerate(source_distance):
            neighbors = distances <= config.local_consistency_radius
            if not np.any(neighbors):
                continue
            local_displacement = np.median(
                classical_displacement[neighbors],
                axis=0,
            )
            disagreement = np.linalg.norm(
                learned_displacement[index] - local_displacement
            )
            keep[index] = disagreement <= config.maximum_displacement_disagreement
        return learned_source[keep], learned_destination[keep]


class HybridGridMotionEstimator(_HybridCorrespondenceMixin, GridMotionEstimator):
    """Unified classical/XFeat estimator without the live foreground guard."""

    def __init__(self, config: StabilizerConfig) -> None:
        GridMotionEstimator.__init__(self, config)
        self._initialize_hybrid(config)


class HybridForegroundMotionEstimator(
    _HybridCorrespondenceMixin,
    ForegroundGuardedEstimator,
):
    """Unified estimator with live spatial foreground/background consensus."""

    def __init__(
        self,
        config: StabilizerConfig,
        guard: Optional[ForegroundConfig] = None,
    ) -> None:
        ForegroundGuardedEstimator.__init__(self, config, guard)
        self._initialize_hybrid(config)
