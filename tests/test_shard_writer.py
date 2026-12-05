"""Tests for shard planning, writer, and resume state."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pandas as pd

from src.preprocess.shard_writer import (
    INDEX_COLUMNS,
    ShardSpec,
    ShardState,
    ShardWriter,
    failures_part_path,
    index_part_path,
    plan_shards,
)
from tests.fixtures.make_fixture import pattern_image


def _kept_frame() -> pd.DataFrame:
    names = [f"train-{index}" for index in range(5)] + ["val-0"]
    splits = ["train"] * 5 + ["val"]
    return pd.DataFrame({"image_name": names, "split": splits})


def test_plan_shards_is_deterministic_and_complete() -> None:
    kept = _kept_frame()

    specs_first, assignment_first = plan_shards(kept, images_per_shard=2)
    specs_second, assignment_second = plan_shards(kept, images_per_shard=2)

    assert [(s.split, s.shard_id) for s in specs_first] == [
        (s.split, s.shard_id) for s in specs_second
    ]
    assert {name: spec.relative_path for name, spec in assignment_first.items()} == {
        name: spec.relative_path for name, spec in assignment_second.items()
    }
    assert sum(spec.expected_rows for spec in specs_first) == len(kept)
    assert {spec.split for spec in specs_first} == {"train", "val"}


def test_plan_shards_respects_shard_budget() -> None:
    specs, _ = plan_shards(_kept_frame(), images_per_shard=2)

    train_specs = [spec for spec in specs if spec.split == "train"]
    assert len(train_specs) == 3
    assert sum(spec.expected_rows for spec in train_specs) == 5


def _index_row(key: str, shard: str) -> dict:
    return {
        "image_name": f"{key}.jpg",
        "class": "deer",
        "class_idx": 3,
        "split": "train",
        "route": "Path_A",
        "shard": shard,
        "key": key,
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
        "config_hash": "cfg12345",
        "bbox_xyxy": "[0.1,0.1,0.5,0.5]",
    }


def _jpeg_bytes() -> bytes:
    buffer = io.BytesIO()
    pattern_image((64, 64)).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def test_writer_publishes_shard_and_state(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    scratch = tmp_path / "scratch"
    spec = ShardSpec("train", 0, "train/shard-0000.tar", expected_rows=2)

    writer = ShardWriter(spec, artifacts, scratch, "cfg12345", "manifest123")
    for key in ("a", "b"):
        writer.add(
            key,
            _jpeg_bytes(),
            {"image_name": f"{key}.jpg", "bbox_xyxy": None},
            _index_row(key, spec.relative_path),
        )
    outcome = writer.finalize(ShardState(artifacts))

    assert outcome.rows == 2
    assert outcome.failures == 0
    assert (artifacts / spec.relative_path).is_file()
    assert index_part_path(artifacts, spec).is_file()
    assert failures_part_path(artifacts, spec).is_file()

    with tarfile.open(artifacts / spec.relative_path) as archive:
        assert sorted(archive.getnames()) == ["a.jpg", "a.json", "b.jpg", "b.json"]
        payload = archive.extractfile("a.json")
        assert payload is not None
        assert json.loads(payload.read())["image_name"] == "a.jpg"

    state = ShardState(artifacts)
    assert state.is_complete(spec, config_hash="cfg12345", manifest_sha256="manifest123")
    assert len(state.record(spec)["sha256"]) == 64

    index_df = pd.read_parquet(index_part_path(artifacts, spec))
    assert list(index_df.columns) == list(INDEX_COLUMNS)
    assert len(index_df) == 2


def test_state_invalid_after_part_removal_or_manifest_change(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    scratch = tmp_path / "scratch"
    spec = ShardSpec("train", 0, "train/shard-0000.tar", expected_rows=1)
    state = ShardState(artifacts)

    writer = ShardWriter(spec, artifacts, scratch, "cfg12345", "manifest123")
    writer.add("a", _jpeg_bytes(), {"image_name": "a.jpg"}, _index_row("a", spec.relative_path))
    writer.finalize(state)

    assert state.is_complete(spec, config_hash="cfg12345", manifest_sha256="manifest123")
    assert not state.is_complete(spec, config_hash="other", manifest_sha256="manifest123")
    assert not state.is_complete(spec, config_hash="cfg12345", manifest_sha256="other")

    index_part_path(artifacts, spec).unlink()
    assert not state.is_complete(spec, config_hash="cfg12345", manifest_sha256="manifest123")
