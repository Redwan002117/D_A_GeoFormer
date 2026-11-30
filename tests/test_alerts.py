"""Tests for the automatic flood-detection alerting module (alerts.py)."""

from __future__ import annotations

import os
import torch

from alerts import (
    compute_flood_score,
    severity_for_percentage,
    build_warning_message,
    check_flood_and_alert,
    DEFAULT_THRESHOLD,
    FLOOD_CLASS_INDEX,
)


def _make_logits(flood_fraction: float, size: int = 16) -> torch.Tensor:
    """Build (1, 4, size, size) logits where flood_fraction of pixels are
    confidently class 3 (flooded) and the rest are confidently class 0."""
    logits = torch.zeros(1, 4, size, size)
    n_flood = int(flood_fraction * size * size)
    # Fill the first n_flood pixels with high flood logit.
    flat = logits.view(1, 4, -1)
    flat[:, FLOOD_CLASS_INDEX, :n_flood] = 10.0  # confident flooded
    flat[:, 0, n_flood:] = 10.0  # confident background
    return logits


def test_compute_flood_score_known_fraction():
    logits = _make_logits(0.25, size=16)  # 25% flooded
    score = compute_flood_score(logits)
    assert abs(score["flood_percentage"] - 25.0) < 0.01
    assert score["flood_pixel_count"] == 64  # 256 * 0.25
    assert score["total_pixel_count"] == 256
    assert abs(score["class_fractions"]["flooded"] - 0.25) < 0.01
    assert abs(score["class_fractions"]["background"] - 0.75) < 0.01


def test_compute_flood_score_zero_flood():
    logits = _make_logits(0.0, size=16)
    score = compute_flood_score(logits)
    assert score["flood_percentage"] == 0.0
    assert score["flood_pixel_count"] == 0


def test_compute_flood_score_all_flood():
    logits = _make_logits(1.0, size=16)
    score = compute_flood_score(logits)
    assert score["flood_percentage"] == 100.0
    assert score["flood_pixel_count"] == 256


def test_compute_flood_score_3d_input():
    # (C, H, W) without batch dim should still work.
    logits = _make_logits(0.5, size=8).squeeze(0)
    score = compute_flood_score(logits)
    assert abs(score["flood_percentage"] - 50.0) < 0.01


def test_severity_bands():
    assert severity_for_percentage(0.0) == "none"
    assert severity_for_percentage(4.9) == "none"
    assert severity_for_percentage(5.0) == "low"
    assert severity_for_percentage(19.9) == "low"
    assert severity_for_percentage(20.0) == "medium"
    assert severity_for_percentage(49.9) == "medium"
    assert severity_for_percentage(50.0) == "high"
    assert severity_for_percentage(100.0) == "high"


def test_severity_custom_threshold():
    assert severity_for_percentage(10.0, threshold=10.0) == "low"
    assert severity_for_percentage(9.9, threshold=10.0) == "none"


def test_build_warning_message_none():
    assert build_warning_message(1.0, 5.0, "none") is None


def test_build_warning_message_has_text():
    msg = build_warning_message(12.4, 5.0, "medium", source="test")
    assert msg is not None
    assert "FLOOD WARNING" in msg
    assert "12.4" in msg
    assert "medium" in msg
    assert "test" in msg


def test_check_flood_and_alert_no_warning():
    logits = _make_logits(0.01, size=16)  # 1% flooded, below default 5% threshold
    result = check_flood_and_alert(logits, source="unit test")
    assert result["flood_detected"] is False
    assert result["severity"] == "none"
    assert result["warning"] is None
    assert result["threshold"] == DEFAULT_THRESHOLD


def test_check_flood_and_alert_warning():
    logits = _make_logits(0.30, size=16)  # 30% flooded, above default 5% threshold
    result = check_flood_and_alert(logits, source="unit test")
    assert result["flood_detected"] is True
    assert result["severity"] == "medium"
    assert result["warning"] is not None
    assert "FLOOD WARNING" in result["warning"]
    assert "medium" in result["warning"]
    assert str(result["flood_percentage"]) in result["warning"]


def test_check_flood_and_alert_env_threshold(monkeypatch):
    monkeypatch.setenv("FLOOD_WARNING_THRESHOLD", "50")
    logits = _make_logits(0.30, size=16)  # 30% flooded, below 50% threshold
    result = check_flood_and_alert(logits, source="env test")
    assert result["flood_detected"] is False
    assert result["severity"] == "none"
    assert result["threshold"] == 50.0


def test_check_flood_and_alert_high_severity():
    logits = _make_logits(0.80, size=16)  # 80% flooded
    result = check_flood_and_alert(logits, source="unit test")
    assert result["flood_detected"] is True
    assert result["severity"] == "high"
    assert "HIGH" in result["warning"].upper() or "high" in result["warning"]


def test_flood_class_index_is_3():
    assert FLOOD_CLASS_INDEX == 3