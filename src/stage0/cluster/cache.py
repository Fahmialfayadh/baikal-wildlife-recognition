"""Stream representative frames from tar archives and cache thumbnails."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.tar_io import for_each_member

from .constants import GRID
from .thumbnails import masked_thumbnail

LOGGER = logging.getLogger(__name__)


def _copy_cached_thumbnails(
    target: dict[str, np.ndarray],
    cached: dict[str, np.ndarray],
    wanted: set[str],
) -> None:
    """Copy readable thumbnails from the cache into the result mapping."""
    for image_name in wanted:
        if image_name in cached:
            target[image_name] = cached[image_name]


def extract_thumbnails(
    reps: pd.DataFrame,
    data_dir: Path,
    cache_dir: Path,
    scratch: Path,
) -> dict[str, np.ndarray]:
    """Read representative frames tar by tar; cache per tar so Colab can resume."""
    thumbnails_by_image: dict[str, np.ndarray] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)

    for tar_file, tar_group in reps.groupby("tar_file", sort=True):
        wanted_images = set(tar_group["image_name"])
        cache_path = cache_dir / f"{tar_file}.npz"

        cached_thumbnails: dict[str, np.ndarray] = {}
        missing_images: set[str] = set()

        if cache_path.exists():
            with np.load(cache_path) as cache_archive:
                cached_names = cache_archive["names"].tolist()
                cached_values = cache_archive["thumbs"]
                for name, thumbnail in zip(cached_names, cached_values):
                    cached_thumbnails[name] = thumbnail
                missing_images = set(cache_archive["missing"].tolist())

        if wanted_images <= set(cached_thumbnails) | missing_images:
            _copy_cached_thumbnails(thumbnails_by_image, cached_thumbnails, wanted_images)
            continue

        members: dict[str, tuple[object, object]] = {}
        for row in tar_group.itertuples(index=False):
            member_path = str(row.tar_member_path)
            members[member_path] = (row.image_name, row.animal_xyxy)

        def handle_member(name: str, data: bytes) -> None:
            image_name, boxes = members[name]
            try:
                cached_thumbnails[image_name] = masked_thumbnail(data, boxes)
            except Exception as exc:  # corrupt JPEG: burst falls back to fewer frames
                LOGGER.warning("skip %s: %s", image_name, exc)

        tar_path = data_dir / str(tar_file)
        if not tar_path.is_file():
            LOGGER.warning("tar not found, bursts fall back to own cluster: %s", tar_path)
            continue

        LOGGER.info("reading %s (%d frames)", tar_path, len(members))
        read_stats = for_each_member(
            tar_path,
            set(members),
            handle_member,
            local_fallback_dir=scratch / "tars",
        )
        if read_stats.missing:
            LOGGER.warning("%s: %d members missing", tar_file, len(read_stats.missing))

        # Remember unreadable frames so a resumed run does not stream the tar again.
        missing_images |= wanted_images - set(cached_thumbnails)

        cached_names = sorted(cached_thumbnails)
        if cached_names:
            thumbnail_array = np.stack([cached_thumbnails[name] for name in cached_names])
        else:
            thumbnail_array = np.zeros((0, GRID, GRID))

        temp_cache_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
        np.savez_compressed(
            temp_cache_path,
            names=np.array(cached_names),
            missing=np.array(sorted(missing_images)),
            thumbs=thumbnail_array,
        )
        temp_cache_path.replace(cache_path)

        _copy_cached_thumbnails(thumbnails_by_image, cached_thumbnails, wanted_images)

    return thumbnails_by_image
