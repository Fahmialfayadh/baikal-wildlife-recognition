"""Audit summaries, cluster diagnostics, and DoD checks for Stage 0 manifests."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.common.schema import ManifestReport, validate_manifest
from src.stage0.manifest import RESCUE_MIN_CONF, RESCUE_SOURCE, ROUTE_FLOOR


def low_conf_rescue_train_mask(manifest_df: pd.DataFrame) -> pd.Series:
    """Flag train animal rows rescued by MDV6 below the training confidence floor."""
    is_train = manifest_df["split"] == "train"
    is_animal = manifest_df["class"] != "no_animals"
    is_mdv6 = manifest_df["detector_source"] == RESCUE_SOURCE
    conf = manifest_df["max_animal_conf"]
    in_low_band = (conf >= ROUTE_FLOOR) & (conf < RESCUE_MIN_CONF)

    return is_train & is_animal & is_mdv6 & in_low_band


def _count_by_class(series: pd.Series, classes: Sequence[str]) -> pd.Series:
    counts = series.value_counts()
    return counts.reindex(classes, fill_value=0)


def build_split_summary(
    manifest_df: pd.DataFrame,
    classes: Sequence[str],
) -> pd.DataFrame:
    """Build per-class split and train pruning table with a TOTAL row."""
    split_counts = pd.crosstab(manifest_df["class"], manifest_df["split"])
    split_counts = split_counts.reindex(
        index=classes,
        columns=["train", "val", "test"],
        fill_value=0,
    )

    train_mask = manifest_df["split"] == "train"
    rescue_mask = low_conf_rescue_train_mask(manifest_df)
    kept_train_mask = train_mask & manifest_df["prune_keep"]

    val_counts = split_counts["val"]
    test_counts = split_counts["test"]
    train_raw = split_counts["train"]
    drop_rescue = _count_by_class(manifest_df.loc[rescue_mask, "class"], classes)
    train_eligible = train_raw - drop_rescue
    train_kept = _count_by_class(manifest_df.loc[kept_train_mask, "class"], classes)
    drop_gdpct = train_eligible - train_kept

    total = split_counts.sum(axis=1)
    kept_total = val_counts + test_counts + train_kept
    val_pct = (val_counts / total * 100.0).round(1)
    test_pct = (test_counts / total * 100.0).round(1)

    summary = pd.DataFrame(
        {
            "total": total,
            "val": val_counts,
            "val_%": val_pct,
            "test": test_counts,
            "test_%": test_pct,
            "train_raw": train_raw,
            "drop_rescue": drop_rescue,
            "drop_gdpct": drop_gdpct,
            "train_kept": train_kept,
            "kept_total": kept_total,
        }
    )

    total_sum = int(total.sum())
    val_sum = int(val_counts.sum())
    test_sum = int(test_counts.sum())
    summary.loc["TOTAL"] = [
        total_sum,
        val_sum,
        round(val_sum / total_sum * 100.0, 1) if total_sum else 0.0,
        test_sum,
        round(test_sum / total_sum * 100.0, 1) if total_sum else 0.0,
        int(train_raw.sum()),
        int(drop_rescue.sum()),
        int(drop_gdpct.sum()),
        int(train_kept.sum()),
        int(kept_total.sum()),
    ]
    return summary


def format_waterfall_report(
    manifest_df: pd.DataFrame,
    summary: pd.DataFrame,
    prune_ratio: float,
) -> str:
    """Format a plain-text count waterfall from active population to kept rows."""
    totals = summary.loc["TOTAL"]
    per_class = summary.drop(index="TOTAL")

    n_rows = int(totals["total"])
    n_bursts = int(manifest_df["burst_group_id"].nunique())
    n_clusters = int(manifest_df["camera_cluster_id"].nunique())
    val_total = int(totals["val"])
    test_total = int(totals["test"])
    train_raw = int(totals["train_raw"])
    drop_rescue = int(totals["drop_rescue"])
    train_eligible = train_raw - drop_rescue
    drop_gdpct = int(totals["drop_gdpct"])
    train_kept = int(totals["train_kept"])
    kept_total = int(totals["kept_total"])

    val_pct = float(totals["val_%"])
    test_pct = float(totals["test_%"])
    train_pct = round(train_raw / n_rows * 100.0, 1) if n_rows else 0.0

    raw_ratio = per_class["train_raw"].max() / max(per_class["train_raw"].min(), 1)
    kept_ratio = per_class["train_kept"].max() / max(per_class["train_kept"].min(), 1)

    no_animals_train = manifest_df.loc[
        (manifest_df["split"] == "train") & (manifest_df["class"] == "no_animals")
    ]
    path_a_rows = no_animals_train.loc[no_animals_train["route_tau_015"] == "Path_A"]
    path_b_rows = no_animals_train.loc[no_animals_train["route_tau_015"] != "Path_A"]
    path_a_kept = int(path_a_rows["prune_keep"].sum())
    path_b_kept = int(path_b_rows["prune_keep"].sum())

    lines = [
        "=== WATERFALL JUMLAH DATA (STAGE 0) ===",
        f"Populasi aktif masuk Stage 0 : {n_rows:>6,} ({n_bursts:,} burst, {n_clusters:,} klaster)",
        f"  -> val  (utuh, 0 drop)     : {val_total:>6,} ({val_pct:.1f}%)",
        f"  -> test (utuh, 0 drop)     : {test_total:>6,} ({test_pct:.1f}%)",
        f"  -> train raw               : {train_raw:>6,} ({train_pct:.1f}%)",
        f"     - drop_rescue (0.15-0.3): {-drop_rescue:>6,}",
        f"     = train eligible        : {train_eligible:>6,}",
        f"     - drop_gdpct (R={prune_ratio:.2f})   : {-drop_gdpct:>6,}",
        f"     = train kept            : {train_kept:>6,}",
        f"Total dipakai (keep = True)  : {kept_total:>6,}",
        f"Rasio max/min train          : {raw_ratio:.1f}x -> {kept_ratio:.1f}x",
        f"no_animals train breakdown   : Path_A {path_a_kept:,}/{len(path_a_rows):,} | Path_B {path_b_kept:,}/{len(path_b_rows):,}",
    ]
    return "\n".join(lines)


def check_leakage(manifest_df: pd.DataFrame) -> tuple[int, int]:
    """Return ``(burst_leak_count, train_val_cluster_overlap_count)``."""
    splits_per_burst = manifest_df.groupby("burst_group_id")["split"].nunique()
    burst_leak = int((splits_per_burst > 1).sum())

    train_clusters = set(manifest_df.loc[manifest_df["split"] == "train", "camera_cluster_id"])
    val_clusters = set(manifest_df.loc[manifest_df["split"] == "val", "camera_cluster_id"])
    cluster_overlap = len(train_clusters & val_clusters)

    return burst_leak, cluster_overlap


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
    max_cluster_frames = frames_per_cluster.groupby("class").max().reindex(classes, fill_value=0)
    max_cluster_pct = (max_cluster_frames / n_frames.replace(0, 1) * 100.0).round(1)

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
        raise ValueError(f"train/val camera_cluster_id overlap: {cluster_overlap} clusters")

    for split_name in ("val", "test"):
        split_rows = manifest_df.loc[manifest_df["split"] == split_name, "class"]
        counts = _count_by_class(split_rows, classes)
        too_low = counts[counts < min_eval_frames].to_dict()
        if too_low:
            raise ValueError(f"{split_name} coverage below {min_eval_frames}: {too_low}")

    return report
