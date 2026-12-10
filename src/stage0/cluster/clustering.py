"""Cluster background hashes and assign camera cluster ids."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from .representatives import representatives
from .thumbnails import background_hash


def cluster_hashes(
    hashes: np.ndarray,
    threshold: float,
    *,
    method: str = "complete",
) -> np.ndarray:
    """Cluster hashes by normalized Hamming distance; labels start at 0."""
    if len(hashes) == 1:
        return np.zeros(1, dtype=int)

    distances = pdist(hashes, metric="hamming")
    tree = linkage(distances, method=method)
    labels = fcluster(tree, t=threshold, criterion="distance") - 1
    return labels


def assign_camera_clusters(
    df: pd.DataFrame,
    thumbs: dict[str, np.ndarray],
    *,
    per_group: int = 3,
    threshold: float = 0.10,
    method: str = "complete",
) -> pd.Series:
    """Return ``camera_cluster_id`` per row of ``df`` (format ``<W>x<H>_cNNNN``)."""
    representative_frames = representatives(df, per_group)

    burst_resolutions = df.groupby("burst_group_id")[["width", "height"]].first()
    burst_thumbnails: dict[str, list[np.ndarray]] = {}

    for row in representative_frames.itertuples(index=False):
        if row.image_name in thumbs:
            burst_thumbnails.setdefault(row.burst_group_id, []).append(thumbs[row.image_name])

    cluster_by_burst: dict[str, str] = {}

    for (frame_width, frame_height), resolution_bursts in burst_resolutions.groupby(
        ["width", "height"]
    ):
        resolution_prefix = f"{int(frame_width)}x{int(frame_height)}"

        hashable_bursts: list[str] = []
        for burst_id in resolution_bursts.index:
            if burst_id in burst_thumbnails:
                hashable_bursts.append(burst_id)

        for burst_id in resolution_bursts.index:
            if burst_id not in burst_thumbnails:
                # No readable frame: keep its own location, never merge it.
                cluster_by_burst[burst_id] = f"{resolution_prefix}_unk_{burst_id}"

        if not hashable_bursts:
            continue

        hash_values = []
        for burst_id in hashable_bursts:
            hash_values.append(background_hash(burst_thumbnails[burst_id]))

        burst_hashes = np.stack(hash_values)
        cluster_labels = cluster_hashes(burst_hashes, threshold, method=method)

        for burst_id, cluster_label in zip(hashable_bursts, cluster_labels):
            cluster_by_burst[burst_id] = f"{resolution_prefix}_c{cluster_label:04d}"

    return df["burst_group_id"].map(cluster_by_burst)
