"""Choose whole camera clusters for validation and whole bursts for test."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _val_score(counts: pd.Series, target: pd.Series, focus_cls: str) -> float:
    """Score how far validation counts are from the target distribution."""
    relative_error = (counts - target) / target
    focus_relative_error = float(relative_error[focus_cls])

    focus_penalty = 2.0 * max(0.0, -focus_relative_error)
    focus_penalty += max(0.0, focus_relative_error)

    other_over_target = np.maximum(0.0, relative_error.drop(index=focus_cls))
    return focus_penalty + 2.5 * float(np.square(other_over_target).sum())


def _pick_val_clusters(
    df: pd.DataFrame,
    rng: np.random.Generator,
    *,
    val_frac: float,
    val_class_cap: float,
    min_val_frac: float = 0.05,
    min_val_frames: int = 2,
) -> set[str]:
    """Greedy scored selection of whole camera clusters, rarest class first."""
    class_counts = df["class"].value_counts()
    target_counts = val_frac * class_counts

    frames_per_cluster = (
        df.groupby(["camera_cluster_id", "class"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=class_counts.index, fill_value=0)
    )
    bursts_per_cluster = (
        df.groupby(["camera_cluster_id", "class"])["burst_group_id"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(columns=class_counts.index, fill_value=0)
    )

    total_clusters = (frames_per_cluster > 0).sum(axis=0)
    total_bursts = bursts_per_cluster.sum(axis=0)
    tie_breakers = {
        cluster: float(rng.random()) for cluster in sorted(frames_per_cluster.index)
    }

    val_counts = pd.Series(0, index=class_counts.index)
    val_class_clusters = pd.Series(0, index=class_counts.index)
    val_class_bursts = pd.Series(0, index=class_counts.index)
    val_clusters: set[str] = set()

    def is_feasible(cluster: str, cap: float) -> bool:
        cluster_counts = frames_per_cluster.loc[cluster]
        present_classes = cluster_counts > 0

        next_counts = val_counts[present_classes] + cluster_counts[present_classes]
        if (next_counts > cap * class_counts[present_classes]).any():
            return False

        remaining_clusters = total_clusters[present_classes] - (
            val_class_clusters[present_classes] + 1
        )
        if ((total_clusters[present_classes] >= 2) & (remaining_clusters < 1)).any():
            return False

        remaining_bursts = total_bursts[present_classes] - (
            val_class_bursts[present_classes]
            + bursts_per_cluster.loc[cluster, present_classes]
        )
        if ((total_bursts[present_classes] >= 3) & (remaining_bursts < 2)).any():
            return False

        return True

    for cls in class_counts.sort_values(kind="stable").index:
        min_needed = max(min_val_frames, int(round(min_val_frac * class_counts[cls])))

        while val_counts[cls] < target_counts[cls]:
            candidates = []
            for cluster in frames_per_cluster.index:
                if cluster in val_clusters:
                    continue
                if frames_per_cluster.at[cluster, cls] <= 0:
                    continue
                candidates.append(cluster)

            feasible = []
            for cluster in candidates:
                if is_feasible(cluster, val_class_cap):
                    feasible.append(cluster)

            if not feasible and val_counts[cls] < min_needed:
                feasible = []
                for cluster in candidates:
                    if is_feasible(cluster, 0.50):
                        feasible.append(cluster)

            if not feasible:
                break

            candidate_scores = []
            for cluster in feasible:
                score = _val_score(
                    val_counts + frames_per_cluster.loc[cluster],
                    target_counts,
                    cls,
                )
                candidate_scores.append((score, tie_breakers[cluster], cluster))

            best_score, _, best_cluster = min(candidate_scores)
            current_score = _val_score(val_counts, target_counts, cls)
            if val_counts[cls] >= min_needed and best_score >= current_score:
                break

            val_clusters.add(best_cluster)
            cluster_counts = frames_per_cluster.loc[best_cluster]
            val_counts += cluster_counts
            val_class_clusters += (cluster_counts > 0).astype(int)
            val_class_bursts += bursts_per_cluster.loc[best_cluster]

    return val_clusters


def split_groups(
    df: pd.DataFrame,
    seed: int,
    *,
    val_frac: float = 0.10,
    test_frac: float = 0.15,
    val_class_cap: float = 0.35,
) -> pd.Series:
    """Return ``train``/``val``/``test`` per row.

    val: whole camera clusters chosen via greedy scored selection (rarest class
    first) while keeping majority frames/bursts for train+test. test: whole
    bursts per class moving closer to ``test_frac``. The rest is train.
    """
    rng = np.random.default_rng(seed)
    class_counts = df["class"].value_counts()
    val_clusters = _pick_val_clusters(
        df,
        rng,
        val_frac=val_frac,
        val_class_cap=val_class_cap,
    )

    split = pd.Series("train", index=df.index)
    split[df["camera_cluster_id"].isin(val_clusters)] = "val"

    train_bursts = (
        df.loc[split == "train"]
        .groupby("burst_group_id")
        .agg(cls=("class", "first"), n=("image_name", "size"))
    )

    test_bursts: set[str] = set()
    for cls, class_bursts in train_bursts.groupby("cls", sort=True):
        target = test_frac * class_counts[cls]
        got = 0
        picked: set[str] = set()

        for burst in rng.permutation(np.array(sorted(class_bursts.index), dtype=object)):
            if len(class_bursts) - len(picked) <= 1:
                break

            burst_size = int(class_bursts.at[burst, "n"])
            if abs(got + burst_size - target) < abs(got - target):
                got += burst_size
                picked.add(str(burst))

        if got < 2 and len(class_bursts) - len(picked) >= 2:
            remaining = class_bursts.drop(index=list(picked)).sort_values(
                "n", kind="stable"
            )
            for burst, row in remaining.iterrows():
                if len(class_bursts) - len(picked) <= 1 or got >= 2:
                    break
                got += int(row["n"])
                picked.add(str(burst))

        if got < 2 and len(class_bursts) >= 2:
            eligible_single = class_bursts[class_bursts["n"] >= 2].sort_values(
                "n", kind="stable"
            )
            if not eligible_single.empty:
                picked = {str(eligible_single.index[0])}

        test_bursts.update(picked)

    split[df["burst_group_id"].isin(test_bursts)] = "test"
    return split
