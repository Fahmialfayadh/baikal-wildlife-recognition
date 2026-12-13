"""Per-class cluster diagnostics for Stage 0 manifests."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def build_cluster_diagnostics(
    manifest_df: pd.DataFrame,
    classes: Sequence[str],
) -> pd.DataFrame:
    """Count frames, bursts, camera clusters, and largest-cluster share per class."""
    grouped = manifest_df.groupby("class")

    n_frames = grouped.size().reindex(classes, fill_value=0)
    n_bursts = grouped["burst_group_id"].nunique().reindex(classes, fill_value=0)
    n_clusters = grouped["camera_cluster_id"].nunique().reindex(classes, fill_value=0)

    frames_per_cluster = manifest_df.groupby(["class", "camera_cluster_id"]).size()
    max_cluster_frames = (
        frames_per_cluster.groupby("class").max().reindex(classes, fill_value=0)
    )
    max_cluster_pct = (
        max_cluster_frames / n_frames.replace(0, 1) * 100.0
    ).round(1)

    return pd.DataFrame(
        {
            "n_frames": n_frames,
            "n_bursts": n_bursts,
            "n_clusters": n_clusters,
            "max_cluster_frames": max_cluster_frames,
            "max_cluster_%": max_cluster_pct,
            "clusters_ge_3": n_clusters >= 3,
        }
    )
