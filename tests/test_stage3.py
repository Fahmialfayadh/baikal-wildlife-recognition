"""Unit tests for Stage 3 dual-route Temperature Scaling, Sugeno FIS, and sequence aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from src.stage3.calibration import (
    apply_dual_route_temperatures,
    expected_calibration_error,
    fit_dual_route_temperatures,
    nll_loss_np,
    softmax_np,
)
from src.stage3.fuzzy import (
    ROIQualityNormalizer,
    SPECIES_RARITY_LEVEL,
    SugenoFISEngine,
    aggregate_burst_logits,
)


def test_dual_route_temperature_scaling_improves_calibration() -> None:
    rng = np.random.default_rng(42)
    n = 400
    n_classes = 8
    y_true = rng.integers(0, n_classes, size=n)
    is_path_a = np.arange(n) < 250

    # Simulate overconfident logits with distinct temperatures per route.
    base_logits = rng.normal(0.0, 1.2, size=(n, n_classes))
    base_logits[np.arange(n), y_true] += 1.8
    overconfident_logits = np.where(is_path_a[:, None], base_logits * 6.0, base_logits * 4.0)

    cal = fit_dual_route_temperatures(overconfident_logits, y_true, is_path_a)
    assert cal.temp_a > 1.5
    assert cal.temp_b > 1.2
    assert cal.temp_a != pytest.approx(cal.temp_b, abs=0.1)
    assert cal.nll_after < cal.nll_before
    assert cal.ece_after < cal.ece_before

    scaled = apply_dual_route_temperatures(
        overconfident_logits, is_path_a, cal.temp_a, cal.temp_b
    )
    probs = softmax_np(scaled)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert nll_loss_np(scaled, y_true) == pytest.approx(cal.nll_after)
    assert 0.0 <= expected_calibration_error(probs, y_true) <= 1.0


def test_sugeno_fis_matches_all_27_rules_exactly() -> None:
    fis = SugenoFISEngine()
    u1_centers = [0.20, 0.65, 0.95]  # Rendah, Sedang, Tinggi
    u2_centers = [15.0, 55.0, 90.0]  # Buruk, Cukup, Baik
    u3_values = [0, 1, 2]            # Umum, Menengah, Langka

    expected_rules = [
        # i=0 (Rendah)
        (0, 0, 0, 95.0, 0.04),
        (0, 0, 1, 95.0, 0.04),
        (0, 0, 2, 95.0, 0.04),
        (0, 1, 0, 91.0, 0.22),
        (0, 1, 1, 95.0, 0.22),
        (0, 1, 2, 95.0, 0.22),
        (0, 2, 0, 79.0, 0.40),
        (0, 2, 1, 93.0, 0.40),
        (0, 2, 2, 95.0, 0.40),
        # i=1 (Sedang)
        (1, 0, 0, 71.0, 0.34),
        (1, 0, 1, 85.0, 0.34),
        (1, 0, 2, 95.0, 0.34),
        (1, 1, 0, 59.0, 0.52),
        (1, 1, 1, 73.0, 0.52),
        (1, 1, 2, 87.0, 0.52),
        (1, 2, 0, 47.0, 0.70),
        (1, 2, 1, 61.0, 0.70),
        (1, 2, 2, 75.0, 0.70),
        # i=2 (Tinggi)
        (2, 0, 0, 39.0, 0.64),
        (2, 0, 1, 53.0, 0.64),
        (2, 0, 2, 67.0, 0.64),
        (2, 1, 0, 27.0, 0.82),
        (2, 1, 1, 41.0, 0.82),
        (2, 1, 2, 55.0, 0.82),
        (2, 2, 0, 15.0, 1.00),
        (2, 2, 1, 29.0, 1.00),
        (2, 2, 2, 43.0, 1.00),
    ]

    for i, j, k, exp_triage, exp_weight in expected_rules:
        w, s = fis.evaluate(u1_centers[i], u2_centers[j], u3_values[k])
        assert w == pytest.approx(exp_weight, abs=1e-6)
        assert s == pytest.approx(exp_triage, abs=1e-6)

    # w_frame must be strictly invariant to u3 (rarity)
    w_common, s_common = fis.evaluate(0.78, 72.0, SPECIES_RARITY_LEVEL["deer"])
    w_rare, s_rare = fis.evaluate(0.78, 72.0, SPECIES_RARITY_LEVEL["wolf"])
    assert w_common == pytest.approx(w_rare, abs=1e-9)
    assert s_rare > s_common

    # Sedang + Baik (0.70) > Tinggi + Buruk (0.64) handles overconfident blur
    w_sharp_med, _ = fis.evaluate(0.65, 90.0, 0)
    w_blur_high, _ = fis.evaluate(0.95, 15.0, 0)
    assert w_sharp_med > w_blur_high

    # R27 (Tinggi, Baik, Langka) -> Standard Review (43.0), R25 -> Auto-Accept (15.0)
    zones = fis.classify_triage_zone([15.0, 43.0, 95.0])
    assert zones == ["Auto-Accept", "Standard Review", "Critical Expert Review"]


def test_roi_quality_normalizer_and_burst_aggregation() -> None:
    normalizer = ROIQualityNormalizer.fit(
        laplacian_sharpness=[10.0, 50.0, 200.0, 500.0, 1000.0],
        local_contrast=[5.0, 15.0, 30.0, 45.0, 60.0],
    )
    scores = normalizer.transform(
        det_conf_effective=[0.85, 0.0],
        bbox_area_ratio=[0.12, 0.0],
        is_ir_grayscale=[False, True],
        laplacian_sharpness=[600.0, 12.0],
        local_contrast=[50.0, 6.0],
    )
    assert np.all((scores >= 0.0) & (scores <= 100.0))
    assert scores[0] > scores[1]

    # Burst of 3 frames: 2 crisp frames vote class 3 (deer), 1 blurry frame votes class 7 (wolf)
    logits = np.array(
        [
            [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.8, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
        ],
        dtype=np.float64,
    )
    fis = SugenoFISEngine()
    weights, _, _ = fis.evaluate_batch(
        margins=[0.90, 0.88, 0.45],
        qualities=[85.0, 82.0, 18.0],
        rarities=[0, 0, 2],
    )
    frame_seq, summary = aggregate_burst_logits(logits, ["b1", "b1", "b1"], weights)
    assert frame_seq.shape == logits.shape
    assert int(np.argmax(summary["burst_logits"][0])) == 3

    # Zero-weight fallback should gracefully fall back to uniform average
    frame_zero, _ = aggregate_burst_logits(logits, ["b1", "b1", "b1"], [0.0, 0.0, 0.0])
    assert np.allclose(frame_zero[0], logits.mean(axis=0))
