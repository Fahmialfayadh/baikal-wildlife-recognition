"""Tests for deterministic crop, strip, and resize geometry."""

from __future__ import annotations

import pytest
from PIL import Image

from src.data.geometry import (
    Box,
    box_to_pixels,
    crop_with_box,
    expand_box,
    feature_resize,
    parse_boxes,
    parse_confs,
    resize_square,
    select_dominant_index,
    strip_bottom,
)


def test_parse_boxes_accepts_json_and_clamps() -> None:
    boxes = parse_boxes("[[0.1, 0.2, 0.5, 0.7], [-0.2, 0.0, 1.4, 0.9]]")

    assert len(boxes) == 2
    assert boxes[1] == Box(0.0, 0.0, 1.0, 0.9)


def test_parse_confs_skips_invalid_values() -> None:
    assert parse_confs('[0.9, "bad", 0.4]') == [0.9, 0.4]


def test_select_dominant_uses_area_times_confidence() -> None:
    boxes = [Box(0.0, 0.0, 0.1, 0.1), Box(0.0, 0.0, 0.5, 0.5)]
    confs = [0.95, 0.5]

    # 0.01 * 0.95 = 0.0095 vs 0.25 * 0.5 = 0.125
    assert select_dominant_index(boxes, confs, conf_floor=0.15) == 1


def test_select_dominant_respects_floor_and_validity() -> None:
    boxes = [Box(0.0, 0.0, 0.2, 0.2), Box(0.5, 0.5, 0.5, 0.5)]
    confs = [0.10, 0.99]

    assert select_dominant_index(boxes, confs, conf_floor=0.15) is None


def test_expand_box_is_clamped_to_frame() -> None:
    expanded = expand_box(Box(0.0, 0.1, 0.9, 1.0), margin=0.18)

    assert expanded.x0 == 0.0
    assert expanded.y1 == 1.0
    assert expanded.x1 <= 1.0


def test_box_to_pixels_keeps_at_least_one_pixel() -> None:
    pixels = box_to_pixels(Box(0.5, 0.5, 0.5, 0.5), width=100, height=50)

    assert pixels == (50, 25, 51, 26)


def test_crop_with_box_returns_expected_size() -> None:
    image = Image.new("RGB", (100, 80), (0, 0, 0))

    crop = crop_with_box(image, Box(0.1, 0.25, 0.5, 0.75))

    assert crop.size == (40, 40)


def test_strip_bottom_drops_banner_area() -> None:
    image = Image.new("RGB", (1280, 720), (0, 0, 0))

    cropped = strip_bottom(image, ratio=0.10)

    assert cropped.size == (1280, 648)


def test_letterbox_preserves_aspect_and_pads() -> None:
    image = Image.new("RGB", (320, 240), (255, 255, 255))

    square = resize_square(image, 100, mode="letterbox", pad_value=114)

    assert square.size == (100, 100)
    # 320x240 -> 100x75, centered at y=12, so the top rows are padding.
    assert square.getpixel((0, 0)) == (114, 114, 114)
    assert square.getpixel((50, 50)) != (114, 114, 114)


def test_stretch_returns_exact_size() -> None:
    image = Image.new("RGB", (320, 240), (10, 20, 30))

    square = resize_square(image, 64, mode="stretch")

    assert square.size == (64, 64)
    assert square.getpixel((0, 0)) == (10, 20, 30)


def test_feature_resize_uses_short_side() -> None:
    image = Image.new("RGB", (640, 360), (0, 0, 0))

    resized = feature_resize(image, 256)

    assert resized.size == (455, 256)


def test_unknown_resize_mode_raises() -> None:
    with pytest.raises(ValueError):
        resize_square(Image.new("RGB", (10, 10)), 32, mode="nearest")
