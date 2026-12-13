"""Leakage and definition-of-done checks for Stage 0 manifests."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.common.schema import ManifestReport, validate_manifest

from .common import count_by_class


def check_leakage(manifest_df: pd.DataFrame) -> tuple[int, int]:
    """Return ``(burst_leak_count, train_val_cluster_overlap_count)``."""
    splits_per_burst = manifest_df.groupby("burst_group_id")["split"].nunique()
    burst_leak = int((splits_per_burst > 1).sum())

    train_clusters = set(
        manifest_df.loc[manifest_df["split"] == "train", "camera_cluster_id"]
    )
    val_clusters = set(
        manifest_df.loc[manifest_df["split"] == "val", "camera_cluster_id"]
    )
    cluster_overlap = len(train_clusters & val_clusters)

    return burst_leak, cluster_overlap


def verify_manifest_dod(
    manifest_df: pd.DataFrame,
    classes: Sequence[str],
    *,
    min_eval_frames: int = 2,
) -> ManifestReport:
    """Validate schema, leakage invariants, and eval coverage across all classes."""
    report = validate_manifest(manifest_df, classes)

    burst_leak, cluster_overlap = check_leakage(manifest_df)
    if burst_leak > 0:
        raise ValueError(f"burst_group_id leakage detected: {burst_leak} bursts")
    if cluster_overlap > 0:
        raise ValueError(
            f"train/val camera_cluster_id overlap: {cluster_overlap} clusters"
        )

    for split_name in ("val", "test"):
        split_rows = manifest_df.loc[
            manifest_df["split"] == split_name,
            "class",
        ]
        counts = count_by_class(split_rows, classes)
        too_low = counts[counts < min_eval_frames].to_dict()
        if too_low:
            raise ValueError(
                f"{split_name} coverage below {min_eval_frames}: {too_low}"
            )

    return report
