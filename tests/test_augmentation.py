"""Tests for Stage 2 training augmentations."""

from __future__ import annotations

import numpy as np
import pytest

A = pytest.importorskip("albumentations")

from src.stage2.augmentation import build_train_augmentation


def test_invalid_path_raises() -> None:
    with pytest.raises(ValueError, match="Invalid path"):
        build_train_augmentation(path=None)
    with pytest.raises(ValueError, match="Invalid path"):
        build_train_augmentation(path="c")


@pytest.mark.parametrize("path", ["a", "A", "b", "B"])
@pytest.mark.parametrize("use_rgb_isonoise", [True, False])
def test_augmentation_preserves_shape_and_dtype(
    path: str, use_rgb_isonoise: bool
) -> None:
    transform = build_train_augmentation(
        use_rgb_isonoise=use_rgb_isonoise,
        path=path,
        seed=42,
    )
    img = np.full((384, 384, 3), 120, dtype=np.uint8)
    out = transform(image=img)["image"]
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_rgb_vs_ir_transforms_differ() -> None:
    rgb_tf = build_train_augmentation(use_rgb_isonoise=True, path="a", seed=42)
    ir_tf = build_train_augmentation(use_rgb_isonoise=False, path="a", seed=42)

    rgb_types = {type(t) for t in rgb_tf.transforms}
    ir_types = {type(t) for t in ir_tf.transforms}

    assert A.ISONoise in rgb_types and A.GaussNoise not in rgb_types
    assert A.GaussNoise in ir_types and A.ISONoise not in ir_types

    ir_bc = next(t for t in ir_tf.transforms if isinstance(t, A.RandomBrightnessContrast))
    assert ir_bc.brightness_limit == (-0.05, 0.15)
    assert ir_bc.contrast_limit == (-0.08, 0.08)
    assert ir_bc.brightness_by_max is False


def test_path_b_uses_lower_blur_and_dropout_prob() -> None:
    tf_a = build_train_augmentation(use_rgb_isonoise=True, path="a")
    tf_b = build_train_augmentation(use_rgb_isonoise=True, path="b")

    blur_a = next(t for t in tf_a.transforms if isinstance(t, A.OneOf))
    blur_b = next(t for t in tf_b.transforms if isinstance(t, A.OneOf))
    drop_a = next(t for t in tf_a.transforms if isinstance(t, A.CoarseDropout))
    drop_b = next(t for t in tf_b.transforms if isinstance(t, A.CoarseDropout))

    assert blur_a.p == pytest.approx(0.20)
    assert blur_b.p == pytest.approx(0.10)
    assert drop_a.p == pytest.approx(0.20)
    assert drop_b.p == pytest.approx(0.10)
    assert drop_a.fill == 114
    assert drop_b.fill == 114
