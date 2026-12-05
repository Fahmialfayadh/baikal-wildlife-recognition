"""Tests for stored tabular and image-quality features."""

from __future__ import annotations

import math
from dataclasses import asdict

import pytest
from PIL import Image

from src.data.features import compute_quality_features
from src.data.geometry import Box
from tests.fixtures.make_fixture import pattern_image


def _features(image: Image.Image, **kwargs):
    defaults = dict(
        box=None,
        num_detections=0,
        is_path_a=False,
        det_conf_raw=0.0,
        det_conf_effective=0.0,
        sharpness_size=128,
    )
    defaults.update(kwargs)
    return compute_quality_features(image, **defaults)


def test_grayscale_frame_is_flagged_as_ir() -> None:
    gray = Image.new("RGB", (64, 64), (128, 128, 128))
    color = Image.new("RGB", (64, 64), (200, 50, 50))

    assert _features(gray).is_ir_grayscale is True
    assert _features(color).is_ir_grayscale is False


def test_constant_image_has_zero_sharpness_and_contrast() -> None:
    flat = Image.new("RGB", (64, 64), (80, 80, 80))

    features = _features(flat)

    assert features.laplacian_sharpness == 0.0
    assert features.local_contrast == 0.0


def test_pattern_has_non_zero_sharpness() -> None:
    features = _features(pattern_image((256, 256)))

    assert features.laplacian_sharpness > 0.0
    assert features.local_contrast > 0.0


def test_bbox_geometry_features() -> None:
    image = Image.new("RGB", (100, 200), (100, 100, 100))

    features = _features(
        image,
        box=Box(0.1, 0.2, 0.5, 0.6),
        num_detections=3,
        is_path_a=True,
        det_conf_raw=0.8,
        det_conf_effective=0.8,
    )

    assert features.bbox_area_ratio == pytest.approx(0.16)
    assert features.bbox_aspect_ratio == pytest.approx(0.5)
    assert features.bbox_edge_margin == pytest.approx(0.1)
    assert features.is_path_a is True
    assert features.num_detections == 3
    assert features.feature_valid is True


def test_path_b_has_no_bbox_but_stays_valid() -> None:
    features = _features(Image.new("RGB", (64, 64), (0, 0, 0)))

    assert features.bbox_xyxy is None
    assert features.bbox_area_ratio == 0.0
    assert features.bbox_aspect_ratio == 0.0
    assert features.bbox_edge_margin == 0.0
    assert features.feature_valid is True


def test_degenerate_box_marks_row_invalid() -> None:
    features = _features(
        Image.new("RGB", (64, 64), (0, 0, 0)),
        box=Box(0.5, 0.5, 0.5, 0.5),
    )

    assert features.feature_valid is False


def test_all_numeric_features_are_finite() -> None:
    features = _features(
        pattern_image((320, 240)),
        box=Box(0.0, 0.0, 1.0, 1.0),
        det_conf_raw=float("nan"),
    )

    for key, value in asdict(features).items():
        if isinstance(value, float):
            assert math.isfinite(value), key


def test_json_payload_is_serializable() -> None:
    payload = _features(pattern_image((64, 64))).to_json()

    assert payload.startswith("{")
    assert '"is_ir_grayscale"' in payload
