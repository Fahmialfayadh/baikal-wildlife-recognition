"""Build the Stage 0 manifest: join inputs, group split, and GDP-CT train pruning.

See ``IMPORTANT.md`` sections 2-3 for the split and pruning specification.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.geometry import parse_boxes, parse_confs

DEFAULT_PRUNE_RATIO = 0.40
NO_ANIMALS_PATH_A_SHARE = 0.60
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


def water_fill_keep(counts: dict[str, int], target_keep: int) -> dict[str, int]:
    """Allocate ``target_keep`` across groups via exact integer water-filling."""
    if not counts:
        return {}
    if target_keep <= 0:
        return {key: 0 for key in counts}
    if sum(counts.values()) <= target_keep:
        return {key: int(val) for key, val in counts.items()}

    ordered = sorted(
        ((int(val), key) for key, val in counts.items()),
        key=lambda item: (item[0], item[1]),
    )
    kept: dict[str, int] = {}
    remaining = int(target_keep)
    for idx, (count, key) in enumerate(ordered):
        left = len(ordered) - idx
        if count * left <= remaining:
            kept[key] = count
            remaining -= count
        else:
            base, extra = divmod(remaining, left)
            split_at = left - extra
            for pos, (_, tail_key) in enumerate(ordered[idx:]):
                kept[tail_key] = base + (1 if pos >= split_at else 0)
            break
    return kept


def _val_score(counts: pd.Series, target: pd.Series, focus_cls: str) -> float:
    rel = (counts - target) / target
    focus_rel = float(rel[focus_cls])
    focus_penalty = 2.0 * max(0.0, -focus_rel) + max(0.0, focus_rel)
    other_over = np.maximum(0.0, rel.drop(index=focus_cls))
    return focus_penalty + 2.5 * float(np.square(other_over).sum())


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
    n_class = df["class"].value_counts()
    target = val_frac * n_class
    per_cluster = (
        df.groupby(["camera_cluster_id", "class"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=n_class.index, fill_value=0)
    )
    bursts_per_cluster = (
        df.groupby(["camera_cluster_id", "class"])["burst_group_id"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(columns=n_class.index, fill_value=0)
    )
    total_clusters = (per_cluster > 0).sum(axis=0)
    total_bursts = bursts_per_cluster.sum(axis=0)
    tie = {cluster: float(rng.random()) for cluster in sorted(per_cluster.index)}

    val_counts = pd.Series(0, index=n_class.index)
    val_cls_clusters = pd.Series(0, index=n_class.index)
    val_cls_bursts = pd.Series(0, index=n_class.index)
    val_clusters: set[str] = set()

    def is_feasible(cluster: str, cap: float) -> bool:
        row = per_cluster.loc[cluster]
        present = row > 0
        if ((val_counts[present] + row[present]) > cap * n_class[present]).any():
            return False
        rem_clusters = total_clusters[present] - (val_cls_clusters[present] + 1)
        if ((total_clusters[present] >= 2) & (rem_clusters < 1)).any():
            return False
        rem_bursts = total_bursts[present] - (
            val_cls_bursts[present] + bursts_per_cluster.loc[cluster, present]
        )
        if ((total_bursts[present] >= 3) & (rem_bursts < 2)).any():
            return False
        return True

    for cls in n_class.sort_values(kind="stable").index:
        min_needed = max(min_val_frames, int(round(min_val_frac * n_class[cls])))
        while val_counts[cls] < target[cls]:
            candidates = [
                cluster
                for cluster in per_cluster.index
                if cluster not in val_clusters and per_cluster.at[cluster, cls] > 0
            ]
            feasible = [c for c in candidates if is_feasible(c, val_class_cap)]
            if not feasible and val_counts[cls] < min_needed:
                feasible = [c for c in candidates if is_feasible(c, 0.50)]
            if not feasible:
                break

            best_score, _, best_cluster = min(
                (_val_score(val_counts + per_cluster.loc[c], target, cls), tie[c], c)
                for c in feasible
            )
            current_score = _val_score(val_counts, target, cls)
            if val_counts[cls] >= min_needed and best_score >= current_score:
                break

            val_clusters.add(best_cluster)
            row = per_cluster.loc[best_cluster]
            val_counts += row
            val_cls_clusters += (row > 0).astype(int)
            val_cls_bursts += bursts_per_cluster.loc[best_cluster]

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
    n_class = df["class"].value_counts()
    val_clusters = _pick_val_clusters(df, rng, val_frac=val_frac, val_class_cap=val_class_cap)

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
        picked: set[str] = set()
        for burst in rng.permutation(np.array(sorted(group.index), dtype=object)):
            if len(group) - len(picked) <= 1:
                break
            n = int(group.at[burst, "n"])
            if abs(got + n - target) < abs(got - target):
                got += n
                picked.add(str(burst))
        if got < 2 and len(group) - len(picked) >= 2:
            remaining = group.drop(index=list(picked)).sort_values("n", kind="stable")
            for burst, row in remaining.iterrows():
                if len(group) - len(picked) <= 1 or got >= 2:
                    break
                got += int(row["n"])
                picked.add(str(burst))
        if got < 2 and len(group) >= 2:
            eligible_single = group[group["n"] >= 2].sort_values("n", kind="stable")
            if not eligible_single.empty:
                picked = {str(eligible_single.index[0])}
        test_bursts.update(picked)

    split[df["burst_group_id"].isin(test_bursts)] = "test"
    return split


def _allocate_no_animals_routes(
    path_a_count: int,
    path_b_count: int,
    quota: int,
    path_a_share: float = NO_ANIMALS_PATH_A_SHARE,
) -> tuple[int, int]:
    """Split ``no_animals`` quota across Path_A (hard negs) and Path_B (0-det)."""
    target_a = min(path_a_count, round(path_a_share * quota))
    target_b = min(path_b_count, quota - target_a)
    leftover = quota - (target_a + target_b)
    if leftover > 0:
        extra_a = min(path_a_count - target_a, leftover)
        target_a += extra_a
        target_b += min(path_b_count - target_b, leftover - extra_a)
    return target_a, target_b


def prune_keep(
    df: pd.DataFrame,
    *,
    prune_ratio: float = DEFAULT_PRUNE_RATIO,
    no_animals_path_a_share: float = NO_ANIMALS_PATH_A_SHARE,
) -> pd.Series:
    """Train-only GDP-CT two-stage water-filling pruning; val/test stay intact."""
    is_train = df["split"] == "train"
    conf = df["max_animal_conf"]
    low_conf_rescue = (
        (df["class"] != "no_animals")
        & (df["detector_source"] == RESCUE_SOURCE)
        & (conf >= ROUTE_FLOOR)
        & (conf < RESCUE_MIN_CONF)
    )
    keep = ~low_conf_rescue
    eligible = df.loc[is_train & keep]
    if eligible.empty or prune_ratio <= 0.0:
        return keep | ~is_train

    target_keep = round((1.0 - prune_ratio) * len(eligible))
    class_counts = eligible["class"].value_counts().to_dict()
    class_quotas = water_fill_keep(class_counts, target_keep)

    for cls, cls_df in eligible.groupby("class", sort=False):
        quota = class_quotas[cls]
        if quota >= len(cls_df):
            continue
        keep.loc[cls_df.index] = False
        if cls == "no_animals":
            path_a = cls_df[cls_df["route_tau_015"] == "Path_A"]
            path_b = cls_df[cls_df["route_tau_015"] != "Path_A"]
            quota_a, quota_b = _allocate_no_animals_routes(
                len(path_a), len(path_b), quota, no_animals_path_a_share
            )
            _keep_by_burst_quota(path_a, quota_a, keep)
            _keep_by_burst_quota(path_b, quota_b, keep)
        else:
            _keep_by_burst_quota(cls_df, quota, keep)

    return keep | ~is_train


def _keep_by_burst_quota(sub_df: pd.DataFrame, quota: int, keep: pd.Series) -> None:
    if sub_df.empty or quota <= 0:
        return
    burst_counts = sub_df.groupby("burst_group_id", sort=False).size().to_dict()
    burst_quotas = water_fill_keep(burst_counts, quota)
    for burst, group in sub_df.groupby("burst_group_id", sort=False):
        k = burst_quotas[burst]
        if k > 0:
            keep.loc[_spread_top(group, k)] = True


def _spread_top(group: pd.DataFrame, cap: int) -> list:
    """Split the burst into ``cap`` time chunks and take the best-conf frame of each."""
    ordered = group.sort_values("seq_idx", kind="stable")
    if len(ordered) <= cap:
        return ordered.index.tolist()
    chunks = np.array_split(np.arange(len(ordered)), cap)
    return [ordered["max_animal_conf"].iloc[chunk].idxmax() for chunk in chunks]


def finalize(
    df: pd.DataFrame,
    seed: int,
    *,
    prune_ratio: float = DEFAULT_PRUNE_RATIO,
    min_eval_frames: int = 2,
) -> pd.DataFrame:
    """Add ``split``, ``prune_keep`` and ``keep``; verify leakage and coverage."""
    df = df.copy()
    df["split"] = split_groups(df, seed)
    df["prune_keep"] = prune_keep(df, prune_ratio=prune_ratio)
    df["keep"] = (df["split"] != "train") | df["prune_keep"]

    if not (df.groupby("burst_group_id")["split"].nunique() == 1).all():
        raise ValueError("burst_group_id spans multiple splits")
    train_clusters = set(df.loc[df["split"] == "train", "camera_cluster_id"])
    val_clusters = set(df.loc[df["split"] == "val", "camera_cluster_id"])
    if train_clusters & val_clusters:
        raise ValueError("val camera_cluster_id overlaps train")

    classes = sorted(df["class"].unique())
    counts = (
        df.groupby(["class", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=classes, columns=["train", "val", "test"], fill_value=0)
    )
    bad_train = counts.index[counts["train"] < 1].tolist()
    if bad_train:
        raise ValueError(f"classes missing from train: {bad_train}")
    for split_name in ("val", "test"):
        bad = {
            cls: int(counts.at[cls, split_name])
            for cls in classes
            if counts.at[cls, split_name] < min_eval_frames
        }
        if bad:
            raise ValueError(f"classes below {min_eval_frames} frames in {split_name}: {bad}")
    return df
