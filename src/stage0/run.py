"""Stage 0 entry point: inputs on Drive -> ``stage0/manifest_splits.parquet``."""

from __future__ import annotations

import logging

import pandas as pd

from src.common.config import Config
from src.common.io import atomic_write_parquet
from src.common.paths import resolve_paths
from src.common.schema import MANIFEST_REQUIRED_COLUMNS, validate_manifest
from src.stage0.cluster import assign_camera_clusters, extract_thumbnails, representatives
from src.stage0.manifest import DEFAULT_PRUNE_RATIO, finalize, join_inputs
from src.stage0.report import low_conf_rescue_train_mask

LOGGER = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    per_group: int = 3,
    threshold: float = 0.25,
    linkage_method: str = "average",
    prune_ratio: float = DEFAULT_PRUNE_RATIO,
) -> pd.DataFrame:
    paths = resolve_paths(cfg)
    data_dir = paths.data_dir

    available_df = pd.read_parquet(data_dir / "available_images_in_tars.parquet")
    stage1_df = pd.read_parquet(paths.stage1)
    meta_df = pd.read_csv(data_dir / "metadata.csv", usecols=["image_name", "tar_member_path"])
    df = join_inputs(available_df, stage1_df, meta_df)
    LOGGER.info(
        "inputs: available=%d, stage1=%d -> joined=%d rows, %d bursts",
        len(available_df),
        len(stage1_df),
        len(df),
        df["burst_group_id"].nunique(),
    )

    thumbs = extract_thumbnails(
        representatives(df, per_group),
        data_dir,
        cache_dir=paths.manifest.parent / "_bg_thumbs",
        scratch=paths.scratch,
    )
    df["camera_cluster_id"] = assign_camera_clusters(
        df, thumbs, per_group=per_group, threshold=threshold, method=linkage_method
    )
    LOGGER.info(
        "clusters: %d unique (threshold=%.2f, method=%s)",
        df["camera_cluster_id"].nunique(),
        threshold,
        linkage_method,
    )

    df = finalize(df, cfg.seed, prune_ratio=prune_ratio)
    train_mask = df["split"] == "train"
    drop_rescue = int(low_conf_rescue_train_mask(df).sum())
    train_raw = int(train_mask.sum())
    train_kept = int((train_mask & df["prune_keep"]).sum())
    drop_gdpct = (train_raw - drop_rescue) - train_kept
    LOGGER.info(
        "split: train=%d, val=%d, test=%d",
        train_raw,
        int((df["split"] == "val").sum()),
        int((df["split"] == "test").sum()),
    )
    LOGGER.info(
        "train pruning (R_prune=%.2f): raw=%d -> -%d rescue -> %d eligible -> -%d gdpct -> %d kept (total keep=True: %d)",
        prune_ratio,
        train_raw,
        drop_rescue,
        train_raw - drop_rescue,
        drop_gdpct,
        train_kept,
        int(df["keep"].sum()),
    )

    columns = list(MANIFEST_REQUIRED_COLUMNS) + ["seq_idx"]
    df = df[columns]
    validate_manifest(df, cfg.classes)
    atomic_write_parquet(df, paths.manifest)
    LOGGER.info("wrote %s", paths.manifest)
    return df
