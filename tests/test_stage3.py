"""Unit tests for Stage 3 Sequence Aggregation with Simple Average."""

from __future__ import annotations

import numpy as np
import pytest

from src.stage3 import SimpleSequenceAggregator, apply_temperature_scaling


def test_apply_temperature_scaling():
    logits = np.array([[2.0, 1.0, 0.0], [0.5, 1.5, 0.5]])
    probs = apply_temperature_scaling(logits, temperature=2.0)
    
    assert probs.shape == (2, 3)
    # Check that rows sum to 1.0
    np.testing.assert_allclose(np.sum(probs, axis=1), [1.0, 1.0], atol=1e-6)


def test_simple_sequence_aggregator_dl():
    aggregator = SimpleSequenceAggregator(temperature_a=1.0, temperature_b=1.5, num_classes=3)
    
    frame_preds = [
        {"scores": np.array([2.0, 0.5, -1.0]), "route": "Path_A", "is_dl": True},
        {"scores": np.array([1.5, 1.0, -0.5]), "route": "Path_B", "is_dl": True},
    ]
    
    result = aggregator.aggregate_burst(frame_preds)
    
    assert result["frame_count"] == 2
    assert "pred_class_idx" in result
    assert "confidence" in result
    assert len(result["aggregated_probs"]) == 3
    np.testing.assert_allclose(np.sum(result["aggregated_probs"]), 1.0, atol=1e-6)


def test_simple_sequence_aggregator_xgb():
    aggregator = SimpleSequenceAggregator(num_classes=3)
    
    frame_preds = [
        {"scores": np.array([0.7, 0.2, 0.1]), "is_dl": False},
        {"scores": np.array([0.6, 0.3, 0.1]), "is_dl": False},
    ]
    
    result = aggregator.aggregate_burst(frame_preds)
    
    assert result["frame_count"] == 2
    assert result["pred_class_idx"] == 0
    np.testing.assert_allclose(result["aggregated_probs"], [0.65, 0.25, 0.1], atol=1e-6)
