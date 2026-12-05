"""Tests for the Stage 0 manifest and materialization index contracts."""

from __future__ import annotations

import pandas as pd
import pytest

from src.common.schema import SchemaError, validate_index, validate_manifest

CLASSES = ("badger", "bear", "boar", "deer", "hare", "lynx", "no_animals", "wolf")


def _row(
    image_name: str,
    split: str,
    keep: bool,
    prune_keep: bool,
    *,
    confs: str = "[0.9]",
    boxes: str = "[[0.1, 0.1, 0.5, 0.5]]",
    max_conf: float = 0.9,
    route: str = "Path_A",
    cluster: str | None = "c1",
) -> dict:
    return {
        "image_name": image_name,
        "class": "deer",
        "split": split,
        "keep": keep,
        "prune_keep": prune_keep,
        "burst_group_id": "deer_b0001",
        "camera_cluster_id": cluster,
        "width": 1280,
        "height": 720,
        "detector_source": "dataset_json",
        "max_animal_conf": max_conf,
        "route_tau_015": route,
        "animal_confs": confs,
        "animal_xyxy": boxes,
        "tar_file": "deer.tar",
        "tar_member_path": f"deer/{image_name}",
    }


def _manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _row("a.jpg", "train", keep=True, prune_keep=True),
            _row(
                "b.jpg",
                "train",
                keep=False,
                prune_keep=False,
                confs="[]",
                boxes="[]",
                max_conf=0.2,
                route="Path_B",
                cluster=None,
            ),
            _row(
                "c.jpg",
                "val",
                keep=True,
                prune_keep=False,
                confs="[]",
                boxes="[]",
                max_conf=0.0,
                route="Path_B",
            ),
        ]
    )


def test_valid_manifest_passes() -> None:
    report = validate_manifest(_manifest(), CLASSES)

    assert report.rows == 3
    assert report.kept == 2
    assert report.per_split == {"train": 2, "val": 1}


def test_unsorted_confidences_raise() -> None:
    df = _manifest()
    df.loc[0, "animal_confs"] = "[0.4, 0.9]"
    df.loc[0, "animal_xyxy"] = "[[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4]]"

    with pytest.raises(SchemaError, match="sorted descending"):
        validate_manifest(df, CLASSES)


def test_conf_box_length_mismatch_raises() -> None:
    df = _manifest()
    df.loc[0, "animal_confs"] = "[0.9, 0.8]"

    with pytest.raises(SchemaError, match="length mismatch"):
        validate_manifest(df, CLASSES)


def test_eval_rows_cannot_be_dropped() -> None:
    df = _manifest()
    df.loc[2, "keep"] = False

    with pytest.raises(SchemaError, match="keep must equal"):
        validate_manifest(df, CLASSES)


def test_keep_consistency_for_train() -> None:
    df = _manifest()
    df.loc[0, "prune_keep"] = False

    with pytest.raises(SchemaError, match="keep must equal"):
        validate_manifest(df, CLASSES)


def test_kept_rows_need_camera_cluster() -> None:
    df = _manifest()
    df.loc[0, "camera_cluster_id"] = None

    with pytest.raises(SchemaError, match="camera_cluster_id"):
        validate_manifest(df, CLASSES)


def test_missing_column_raises() -> None:
    df = _manifest().drop(columns=["tar_member_path"])

    with pytest.raises(SchemaError, match="missing columns"):
        validate_manifest(df, CLASSES)


def _index_row(class_name: str = "deer", class_idx: int = 3) -> dict:
    return {
        "image_name": "a.jpg",
        "class": class_name,
        "class_idx": class_idx,
        "split": "train",
        "route": "Path_A",
        "shard": "train/shard-0000.tar",
        "key": "a",
        "det_conf_raw": 0.9,
        "det_conf_effective": 0.9,
        "is_path_a": True,
        "bbox_area_ratio": 0.16,
        "bbox_aspect_ratio": 0.5,
        "bbox_edge_margin": 0.1,
        "is_ir_grayscale": False,
        "mean_luminance": 100.0,
        "laplacian_sharpness": 12.0,
        "local_contrast": 20.0,
        "feature_valid": True,
        "burst_group_id": "deer_b0001",
        "camera_cluster_id": "c1",
        "config_hash": "abcd1234",
    }


def test_valid_index_passes() -> None:
    validate_index(pd.DataFrame([_index_row()]), CLASSES)


def test_index_class_idx_mismatch_raises() -> None:
    with pytest.raises(SchemaError, match="class_idx"):
        validate_index(pd.DataFrame([_index_row(class_idx=0)]), CLASSES)


def test_index_rejects_nan_features() -> None:
    row = _index_row()
    row["local_contrast"] = float("nan")

    with pytest.raises(SchemaError, match="NaN"):
        validate_index(pd.DataFrame([row]), CLASSES)
