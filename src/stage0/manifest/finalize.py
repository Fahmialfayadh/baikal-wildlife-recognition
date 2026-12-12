"""Assemble the final manifest and verify split/coverage invariants."""

from __future__ import annotations

import pandas as pd

from .constants import DEFAULT_PRUNE_RATIO
from .prune import prune_keep
from .split import split_groups


def finalize(
    df: pd.DataFrame,
    seed: int,
    *,
    prune_ratio: float = DEFAULT_PRUNE_RATIO,
    min_eval_frames: int = 2,
) -> pd.DataFrame:
    """Add ``split``, ``prune_keep`` and ``keep``; verify leakage and coverage."""
    result = df.copy()
    result["split"] = split_groups(result, seed)
    result["prune_keep"] = prune_keep(result, prune_ratio=prune_ratio)
    result["keep"] = (result["split"] != "train") | result["prune_keep"]

    splits_per_burst = result.groupby("burst_group_id")["split"].nunique()
    if not (splits_per_burst == 1).all():
        raise ValueError("burst_group_id spans multiple splits")

    train_clusters = set(
        result.loc[result["split"] == "train", "camera_cluster_id"]
    )
    val_clusters = set(result.loc[result["split"] == "val", "camera_cluster_id"])
    if train_clusters & val_clusters:
        raise ValueError("val camera_cluster_id overlaps train")

    classes = sorted(result["class"].unique())
    class_split_counts = (
        result.groupby(["class", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=classes, columns=["train", "val", "test"], fill_value=0)
    )

    bad_train_classes = class_split_counts.index[
        class_split_counts["train"] < 1
    ].tolist()
    if bad_train_classes:
        raise ValueError(f"classes missing from train: {bad_train_classes}")

    for split_name in ("val", "test"):
        bad_counts = {}
        for cls in classes:
            count = int(class_split_counts.at[cls, split_name])
            if count < min_eval_frames:
                bad_counts[cls] = count

        if bad_counts:
            raise ValueError(
                f"classes below {min_eval_frames} frames in {split_name}: {bad_counts}"
            )

    return result
