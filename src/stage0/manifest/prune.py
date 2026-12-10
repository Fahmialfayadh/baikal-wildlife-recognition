"""GDP-CT train pruning with exact integer water-filling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import DEFAULT_PRUNE_RATIO, NO_ANIMALS_PATH_A_SHARE
from .rules import low_conf_rescue_train_mask


def water_fill_keep(counts: dict[str, int], target_keep: int) -> dict[str, int]:
    """Allocate ``target_keep`` across groups via exact integer water-filling."""
    if not counts:
        return {}
    if target_keep <= 0:
        return {key: 0 for key in counts}
    if sum(counts.values()) <= target_keep:
        return {key: int(value) for key, value in counts.items()}

    ordered = []
    for key, value in counts.items():
        ordered.append((int(value), key))
    ordered.sort(key=lambda item: (item[0], item[1]))

    kept: dict[str, int] = {}
    remaining = int(target_keep)

    for index, (count, key) in enumerate(ordered):
        groups_left = len(ordered) - index
        if count * groups_left <= remaining:
            kept[key] = count
            remaining -= count
            continue

        base, extra = divmod(remaining, groups_left)
        split_at = groups_left - extra

        for position, (_, tail_key) in enumerate(ordered[index:]):
            kept[tail_key] = base + (1 if position >= split_at else 0)
        break

    return kept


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
    rescue_mask = low_conf_rescue_train_mask(df)
    keep = ~rescue_mask

    eligible = df.loc[is_train & keep]
    if eligible.empty or prune_ratio <= 0.0:
        return keep | ~is_train

    target_keep = round((1.0 - prune_ratio) * len(eligible))
    class_counts = eligible["class"].value_counts().to_dict()
    class_quotas = water_fill_keep(class_counts, target_keep)

    for cls, class_rows in eligible.groupby("class", sort=False):
        quota = class_quotas[cls]
        if quota >= len(class_rows):
            continue

        keep.loc[class_rows.index] = False

        if cls == "no_animals":
            path_a = class_rows[class_rows["route_tau_015"] == "Path_A"]
            path_b = class_rows[class_rows["route_tau_015"] != "Path_A"]
            quota_a, quota_b = _allocate_no_animals_routes(
                len(path_a),
                len(path_b),
                quota,
                no_animals_path_a_share,
            )
            _keep_by_burst_quota(path_a, quota_a, keep)
            _keep_by_burst_quota(path_b, quota_b, keep)
        else:
            _keep_by_burst_quota(class_rows, quota, keep)

    return keep | ~is_train


def _keep_by_burst_quota(sub_df: pd.DataFrame, quota: int, keep: pd.Series) -> None:
    if sub_df.empty or quota <= 0:
        return

    burst_counts = sub_df.groupby("burst_group_id", sort=False).size().to_dict()
    burst_quotas = water_fill_keep(burst_counts, quota)

    for burst, group in sub_df.groupby("burst_group_id", sort=False):
        burst_quota = burst_quotas[burst]
        if burst_quota > 0:
            keep.loc[_spread_top(group, burst_quota)] = True


def _spread_top(group: pd.DataFrame, cap: int) -> list:
    """Split the burst into ``cap`` time chunks and take the best-conf frame of each."""
    ordered = group.sort_values("seq_idx", kind="stable")
    if len(ordered) <= cap:
        return ordered.index.tolist()

    chunks = np.array_split(np.arange(len(ordered)), cap)
    selected = []
    for chunk in chunks:
        best_index = ordered["max_animal_conf"].iloc[chunk].idxmax()
        selected.append(best_index)
    return selected
