"""Create masked grayscale thumbnails and compute background pHashes."""

from __future__ import annotations

import io
import math
import warnings

import numpy as np
from PIL import Image
from scipy.fft import dct

from src.data.geometry import expand_box, parse_boxes

from .constants import BOX_MARGIN, GRID, HASH_SIZE


def masked_thumbnail(data: bytes, boxes: object) -> np.ndarray:
    """Create a grayscale thumbnail with animal bounding boxes masked as NaN."""
    with Image.open(io.BytesIO(data)) as image:
        # Ask the JPEG decoder for a smaller image to speed up the resize.
        image.draft("L", (GRID * 8, GRID * 8))

        grayscale_image = image.convert("L")
        thumbnail_image = grayscale_image.resize(
            (GRID, GRID),
            Image.Resampling.BILINEAR,
        )

    thumbnail_array = np.asarray(thumbnail_image, dtype=np.float32).copy()

    for box in parse_boxes(boxes):
        expanded_box = expand_box(box, BOX_MARGIN)

        x0 = math.floor(expanded_box.x0 * GRID)
        y0 = math.floor(expanded_box.y0 * GRID)
        x1 = math.ceil(expanded_box.x1 * GRID)
        y1 = math.ceil(expanded_box.y1 * GRID)

        thumbnail_array[y0:y1, x0:x1] = np.nan

    return thumbnail_array


def background_hash(thumbs: list[np.ndarray]) -> np.ndarray:
    """Compute a 64-bit pHash from the NaN-aware mean of masked thumbnails."""
    thumbnail_stack = np.stack(thumbs)

    with warnings.catch_warnings():
        # All-NaN cells are expected when every frame masks the same region.
        warnings.simplefilter("ignore", category=RuntimeWarning)

        background = np.nanmean(thumbnail_stack, axis=0)
        fill_value = np.nanmean(background)

    if np.isnan(fill_value):
        fill_value = 0.0

    background = np.where(np.isnan(background), fill_value, background)

    vertical_frequencies = dct(background, axis=0, norm="ortho")
    frequency_coefficients = dct(vertical_frequencies, axis=1, norm="ortho")

    low_frequency_block = frequency_coefficients[:HASH_SIZE, :HASH_SIZE]
    median_coefficient = np.median(low_frequency_block)

    hash_bits = low_frequency_block > median_coefficient
    return hash_bits.ravel()
