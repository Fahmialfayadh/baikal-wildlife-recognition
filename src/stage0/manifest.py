"""Build the Stage 0 manifest: join inputs, group split, and train-only pruning.

See ``docs/architecture_plan v2.md`` section 2.2 for the rationale.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.geometry import parse_boxes, parse_confs

TAIL_CLASSES = frozenset({"wolf", "lynx", "badger", "hare", "boar"})
# Max frames kept per burst in train (plan: bear 15-20, raised to 50 because bear has few large bursts; deer 3-4, no_animals 0-det 1-2).
BURST_CAPS = {"bear": 50, "deer": 4}
NO_ANIMALS_ZERO_DET_CAP = 2
RESCUE_SOURCE = "mdv6_yolov10_e"
RESCUE_MIN_CONF = 0.30
ROUTE_FLOOR = 0.15


def join_inputs(available: pd.DataFrame, stage1: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Stage 1 rows that exist in a tar, with ``tar_file``/``tar_member_path``/``seq_idx``."""
    avail = available[["image_name", "actual_tar"]].drop_duplicates("image_name")
    # metadata.csv keeps dataset.json order, which is the burst frame order.
    meta_cols = meta[["image_name", "tar_member_path"]].assign(seq_idx=np.arange(len(meta)))
    stage1 = stage1.drop(columns=["tar_file", "tar_member_path"], errors="ignore")

    df = stage1.merge(avail, on="image_name", how="inner").merge(meta_cols, on="image_name", how="left")
    df = df.rename(columns={"actual_tar": "tar_file"})
    missing_member = df["tar_member_path"].isna()
    df.loc[missing_member, "tar_member_path"] = df["class"] + "/" + df["image_name"]
    df["seq_idx"] = df["seq_idx"].fillna(len(meta)).astype(int)
    df = df.sort_values("seq_idx", kind="stable").reset_index(drop=True)
    return _normalize_detections(df)


def _normalize_detections(df: pd.DataFrame) -> pd.DataFrame:
    """Pair confs/boxes, sort by conf descending, store as JSON strings."""
    confs_out, boxes_out = [], []
    for confs, boxes in zip(df["animal_confs"], df["animal_xyxy"]):
        pairs = sorted(
            zip(parse_confs(confs), parse_boxes(boxes)), key=lambda pair: pair[0], reverse=True
        )
        confs_out.append(json.dumps([min(1.0, max(0.0, c)) for c, _ in pairs]))
        boxes_out.append(json.dumps([[b.x0, b.y0, b.x1, b.y1] for _, b in pairs]))
    df = df.copy()
    df["animal_confs"] = confs_out
    df["animal_xyxy"] = boxes_out
    df["max_animal_conf"] = pd.to_numeric(df["max_animal_conf"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    return df


def split_groups(
    df: pd.DataFrame,
    seed: int,
    *,
    val_frac: float = 0.10,
    test_frac: float = 0.15,
    val_class_cap: float = 0.15,
) -> pd.Series:
    """Return ``train``/``val``/``test`` per row.

    val: whole camera clusters, filled rarest class first until each class has
    ~``val_frac`` of its frames; a cluster is skipped if it pushes any class
    above ``val_class_cap``. test: whole bursts per class, a burst is added only
    if it moves the class count closer to ``test_frac``. The rest is train.
    """
    rng = np.random.default_rng(seed)
    n_class = df["class"].value_counts()
    per_cluster = df.groupby(["camera_cluster_id", "class"]).size().unstack(fill_value=0)

    val_counts = pd.Series(0, index=per_cluster.columns)
    val_clusters: set[str] = set()
    for cls in n_class.sort_values(kind="stable").index:
        target = val_frac * n_class[cls]
        candidates = sorted(set(per_cluster.index[per_cluster[cls] > 0]) - val_clusters)
        for cluster in rng.permutation(np.array(candidates, dtype=object)):
            if val_counts[cls] >= target:
                break
            added = val_counts + per_cluster.loc[cluster]
            if (added > val_class_cap * n_class.reindex(added.index)).any():
                continue
            val_counts = added
            val_clusters.add(cluster)

    split = pd.Series("train", index=df.index)
    split[df["camera_cluster_id"].isin(val_clusters)] = "val"

    bursts = (
        df.loc[split == "train"]
        .groupby("burst_group_id")
        .agg(cls=("class", "first"), n=("image_name", "size"))
    )
    test_bursts: set[str] = set()
    for cls, group in bursts.groupby("cls", sort=True):
        target = test_frac * n_class[cls]
        got = 0
        for burst in rng.permutation(np.array(sorted(group.index), dtype=object)):
            n = group.at[burst, "n"]
            if abs(got + n - target) < abs(got - target):
                got += n
                test_bursts.add(burst)
    split[df["burst_group_id"].isin(test_bursts)] = "test"
    return split


def prune_keep(df: pd.DataFrame) -> pd.Series:
    """Train-only burst-aware pruning; val/test rows are always kept."""
    is_train = df["split"] == "train"
    conf = df["max_animal_conf"]
    low_conf_rescue = (
        (df["class"] != "no_animals")
        & (df["detector_source"] == RESCUE_SOURCE)
        & (conf >= ROUTE_FLOOR)
        & (conf < RESCUE_MIN_CONF)
    )
    keep = ~low_conf_rescue

    capped = df["class"].isin(BURST_CAPS) | (
        (df["class"] == "no_animals") & (df["route_tau_015"] == "Path_B")
    )
    candidates = df.loc[is_train & capped & keep]
    keep[is_train & capped] = False
    for burst, group in candidates.groupby("burst_group_id", sort=False):
        cls = group["class"].iat[0]
        cap = BURST_CAPS.get(cls, NO_ANIMALS_ZERO_DET_CAP)
        keep[_spread_top(group, cap)] = True

    return keep | ~is_train


def _spread_top(group: pd.DataFrame, cap: int) -> list:
    """Split the burst into ``cap`` time chunks and take the best-conf frame of each."""
    ordered = group.sort_values("seq_idx", kind="stable")
    if len(ordered) <= cap:
        return ordered.index.tolist()
    chunks = np.array_split(np.arange(len(ordered)), cap)
    return [ordered["max_animal_conf"].iloc[chunk].idxmax() for chunk in chunks]


def finalize(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Add ``split``, ``prune_keep`` and ``keep``; assert the leakage invariants."""
    df = df.copy()
    df["split"] = split_groups(df, seed)
    df["prune_keep"] = prune_keep(df)
    df["keep"] = (df["split"] != "train") | df["prune_keep"]

    assert (df.groupby("burst_group_id")["split"].nunique() == 1).all(), "burst spans splits"
    train_clusters = set(df.loc[df["split"] == "train", "camera_cluster_id"])
    val_clusters = set(df.loc[df["split"] == "val", "camera_cluster_id"])
    assert not train_clusters & val_clusters, "val clusters overlap train"
    return df
