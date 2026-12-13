"""Join Stage 1 detections with tar metadata and normalize boxes/confs."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.geometry import parse_boxes, parse_confs


def join_inputs(
    available: pd.DataFrame,
    stage1: pd.DataFrame,
    meta: pd.DataFrame,
) -> pd.DataFrame:
    """Stage 1 rows that exist in a tar, with ``tar_file``/``tar_member_path``/``seq_idx``."""
    available_by_image = available[["image_name", "actual_tar"]].drop_duplicates("image_name")
    metadata_with_order = meta[["image_name", "tar_member_path"]].assign(
        seq_idx=np.arange(len(meta))
    )
    stage1 = stage1.drop(columns=["tar_file", "tar_member_path"], errors="ignore")

    joined = stage1.merge(available_by_image, on="image_name", how="inner")
    joined = joined.merge(metadata_with_order, on="image_name", how="left")
    joined = joined.rename(columns={"actual_tar": "tar_file"})

    missing_member = joined["tar_member_path"].isna()
    joined.loc[missing_member, "tar_member_path"] = (
        joined["class"] + "/" + joined["image_name"]
    )
    joined["seq_idx"] = joined["seq_idx"].fillna(len(meta)).astype(int)
    joined = joined.sort_values("seq_idx", kind="stable").reset_index(drop=True)

    return _normalize_detections(joined)


def _normalize_detections(df: pd.DataFrame) -> pd.DataFrame:
    """Pair confs/boxes, sort by conf descending, store as JSON strings."""
    confs_out = []
    boxes_out = []

    for confs, boxes in zip(df["animal_confs"], df["animal_xyxy"]):
        pairs = list(zip(parse_confs(confs), parse_boxes(boxes)))
        pairs.sort(key=lambda pair: pair[0], reverse=True)

        clipped_confs = []
        box_values = []
        for conf, box in pairs:
            clipped_confs.append(min(1.0, max(0.0, conf)))
            box_values.append([box.x0, box.y0, box.x1, box.y1])

        confs_out.append(json.dumps(clipped_confs))
        boxes_out.append(json.dumps(box_values))

    df = df.copy()
    df["animal_confs"] = confs_out
    df["animal_xyxy"] = boxes_out
    df["max_animal_conf"] = (
        pd.to_numeric(df["max_animal_conf"], errors="coerce")
        .fillna(0.0)
        .clip(0.0, 1.0)
    )
    return df
