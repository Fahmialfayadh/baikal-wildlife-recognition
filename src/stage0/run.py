"""Stage 0 entry point: inputs on Drive -> ``stage0/manifest_splits.parquet``."""

from __future__ import annotations

import logging

import pandas as pd

from src.common.config import Config
from src.common.io import atomic_write_parquet
from src.common.paths import resolve_paths
from src.common.schema import MANIFEST_REQUIRED_COLUMNS, validate_manifest
from src.stage0.cluster import assign_camera_clusters, extract_thumbnails, representatives
from src.stage0.manifest import finalize, join_inputs

LOGGER = logging.getLogger(__name__)


def run(cfg: Config, *, per_group: int = 3, threshold: float = 0.25) -> pd.DataFrame:
    paths = resolve_paths(cfg)
    data_dir = paths.data_dir

    df = join_inputs(
        pd.read_parquet(data_dir / "available_images_in_tars.parquet"),
        pd.read_parquet(paths.stage1),
        pd.read_csv(data_dir / "metadata.csv", usecols=["image_name", "tar_member_path"]),
    )
    LOGGER.info("joined rows: %d, bursts: %d", len(df), df["burst_group_id"].nunique())

    thumbs = extract_thumbnails(
        representatives(df, per_group),
        data_dir,
        cache_dir=paths.manifest.parent / "_bg_thumbs",
        scratch=paths.scratch,
    )
    df["camera_cluster_id"] = assign_camera_clusters(df, thumbs, per_group=per_group, threshold=threshold)
    df = finalize(df, cfg.seed)

    columns = list(MANIFEST_REQUIRED_COLUMNS) + ["seq_idx"]
    df = df[columns]
    validate_manifest(df, cfg.classes)
    atomic_write_parquet(df, paths.manifest)
    LOGGER.info("wrote %s", paths.manifest)
    return df
