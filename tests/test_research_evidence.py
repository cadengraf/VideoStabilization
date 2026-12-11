"""Checks that prevent contaminated snapshots and misleading timing summaries."""

import json

import numpy as np
import pytest

from jetson_stabilizer.benchmarking.jetson.continuous_run import summarize
from jetson_stabilizer.benchmarking.research_cycle import render_review, sha, verify
from jetson_stabilizer.causal_global_stabilization.quality_filter import AdaptiveKalmanPose


@pytest.fixture
def snapshot(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "method.py").write_text("original implementation\n")
    (tmp_path / "effective_config.yaml").write_text("foreground: {enabled: true}\n")
    (tmp_path / "working-tree.patch").write_text("recorded changes\n")
    record = {"source_sha256": {"method.py": sha(source / "method.py")},
              "effective_config_sha256": sha(tmp_path / "effective_config.yaml"),
              "patch_sha256": sha(tmp_path / "working-tree.patch")}
    (tmp_path / "freeze.json").write_text(json.dumps(record))
    return tmp_path


def test_snapshot_detects_changed_code_and_unrecorded_modules(snapshot):
    verify(snapshot)
    (snapshot / "source" / "extra.py").write_text("unrecorded dependency")
    with pytest.raises(ValueError, match="inventory changed"):
        verify(snapshot)
    (snapshot / "source" / "extra.py").unlink()
    (snapshot / "source" / "method.py").write_text("different implementation")
    with pytest.raises(ValueError, match="source changed"):
        verify(snapshot)


def test_snapshot_detects_changed_effective_settings(snapshot):
    (snapshot / "effective_config.yaml").write_text("foreground: {enabled: false}\n")
    with pytest.raises(ValueError, match="artifact changed"):
        verify(snapshot)


def frame(timestamp, latency, drops=0):
    return {"source_timestamp_s": timestamp, "end_to_end_ms": latency,
            "motion_ms": 5, "warp_ms": 1, "dropped_since_previous": drops,
            "state_reset": 0, "valid_pixel_ratio": 1}


def test_live_summary_excludes_warmup_and_drain_but_uses_entire_window():
    rows = [frame(100, 999), frame(101, 40, 2), frame(102, 10),
            frame(103, 10), frame(104, 999)]
    result = summarize(rows, fps=30, warmup=1, seconds=3)
    assert result["measured_frames"] == 3
    assert result["warmup_frames"] == result["excluded_post_window_frames"] == 1
    assert result["software_delivery_budget_exceedances"] == 1
    assert result["observed_capture_thread_skips"] == 2
    assert result["delivery_to_output_ms"]["p95"] == pytest.approx(37)
    assert result["processed_delivery_cadence_fps"] == 1


def test_live_summary_rejects_invalid_timestamp_order_and_empty_window():
    with pytest.raises(ValueError, match="strictly increasing"):
        summarize([frame(100, 10), frame(100, 20)], 30, 0)
    with pytest.raises(ValueError, match="Fewer than two"):
        summarize([frame(100, 10), frame(101, 20)], 30, 3)


def test_review_refuses_missing_arms_before_creating_video(tmp_path):
    with pytest.raises(ValueError, match="unreadable"):
        render_review([tmp_path / "missing.mp4"], ["missing"], tmp_path / "review.mp4")
    assert not (tmp_path / "review.mp4").exists()


def test_kalman_downweights_low_confidence_outliers_and_resets():
    def make_filter():
        return AdaptiveKalmanPose(np.ones(4) * 0.5, np.ones(4) * 0.003, 3)
    trusted, uncertain = make_filter(), make_filter()
    for _ in range(20):
        trusted.update(np.zeros(4), 1 / 30, 1, np.zeros(4))
        uncertain.update(np.zeros(4), 1 / 30, 1, np.zeros(4))
    high = trusted.update(np.ones(4) * 0.1, 1 / 30, 1, np.zeros(4))
    low = uncertain.update(np.ones(4) * 0.1, 1 / 30, 0.1, np.zeros(4))
    assert np.linalg.norm(low) < np.linalg.norm(high)
    uncertain.reset()
    np.testing.assert_allclose(uncertain.update(np.ones(4), 1 / 30, 1, np.zeros(4)), 1)
