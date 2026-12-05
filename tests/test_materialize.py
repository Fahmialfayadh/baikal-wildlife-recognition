"""End-to-end materialization test on a tiny synthetic archive."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.preprocess.materialize import run
from src.preprocess.qc import load_sample, run_qc
from tests.fixtures.make_fixture import build_fixture_tar, pattern_image

REPO_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "preprocess_v1.yaml"


def _manifest_rows() -> list[dict]:
    common = {
        "tar_file": "deer.tar",
        "detector_source": "dataset_json",
    }
    return [
        {
            **common,
            "image_name": "img1.jpg",
            "class": "deer",
            "split": "train",
            "keep": True,
            "prune_keep": True,
            "burst_group_id": "deer_b1",
            "camera_cluster_id": "c1",
            "width": 320,
            "height": 240,
            "max_animal_conf": 0.9,
            "route_tau_015": "Path_A",
            "animal_confs": "[0.9]",
            "animal_xyxy": "[[0.2,0.2,0.6,0.7]]",
            "tar_member_path": "deer/img1.jpg",
        },
        {
            **common,
            "image_name": "img2.jpg",
            "class": "deer",
            "split": "train",
            "keep": True,
            "prune_keep": True,
            "burst_group_id": "deer_b1",
            "camera_cluster_id": "c1",
            "width": 200,
            "height": 150,
            "max_animal_conf": 0.0,
            "route_tau_015": "Path_B",
            "animal_confs": "[]",
            "animal_xyxy": "[]",
            "tar_member_path": "deer/img2.jpg",
        },
        {
            **common,
            "image_name": "img3.jpg",
            "class": "hare",
            "split": "val",
            "keep": True,
            "prune_keep": False,
            "burst_group_id": "hare_b1",
            "camera_cluster_id": "c2",
            "width": 640,
            "height": 360,
            "max_animal_conf": 0.8,
            "route_tau_015": "Path_A",
            "animal_confs": "[0.8]",
            "animal_xyxy": "[[0.1,0.1,0.5,0.5]]",
            "tar_member_path": "hare/img3.jpg",
        },
        {
            **common,
            "image_name": "img4.jpg",
            "class": "wolf",
            "split": "test",
            "keep": True,
            "prune_keep": False,
            "burst_group_id": "wolf_b1",
            "camera_cluster_id": "c2",
            "width": 320,
            "height": 240,
            "max_animal_conf": 0.0,
            "route_tau_015": "Path_B",
            "animal_confs": "[]",
            "animal_xyxy": "[]",
            "tar_member_path": "wolf/img4.jpg",
        },
    ]


def _prepare_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_dir = tmp_path / "data"
    stage0_dir = data_dir / "stage0"
    stage0_dir.mkdir(parents=True)

    manifest = pd.DataFrame(_manifest_rows())
    manifest_path = stage0_dir / "manifest_splits.parquet"
    manifest.to_parquet(manifest_path, index=False)

    build_fixture_tar(
        data_dir / "deer.tar",
        {
            "deer/img1.jpg": pattern_image((320, 240)),
            "deer/img2.jpg": pattern_image((200, 150), grayscale=True),
            "hare/img3.jpg": pattern_image((640, 360)),
        },
    )

    raw_config = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    raw_config["paths"]["data_dir"] = str(data_dir)
    raw_config["paths"]["scratch"] = str(tmp_path / "scratch")
    raw_config["runtime"]["upload"] = True
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw_config, sort_keys=False), encoding="utf-8")

    return config_path, data_dir, manifest_path


def test_materialize_end_to_end_and_resume(tmp_path: Path) -> None:
    config_path, data_dir, manifest_path = _prepare_workspace(tmp_path)

    dry = run(config_path, dry_run=True)
    assert dry.planned_rows == 4
    assert dry.shards_total == 3
    assert not Path(dry.artifacts_dir).exists()

    result = run(config_path, resume=True)

    assert result.index_rows == 3
    assert result.failures == 1
    assert result.shards_total == 3
    assert result.shards_done == 3

    artifacts = Path(result.artifacts_dir)
    assert (artifacts / "index.parquet").is_file()
    assert (artifacts / "failures.parquet").is_file()
    assert (artifacts / "config_snapshot.yaml").is_file()
    assert (artifacts / "_state" / "done_shards.json").is_file()

    index = pd.read_parquet(artifacts / "index.parquet").set_index("image_name")
    assert set(index.index) == {"img1.jpg", "img2.jpg", "img3.jpg"}

    assert index.loc["img1.jpg", "route"] == "Path_A"
    assert index.loc["img1.jpg", "is_path_a"]
    assert index.loc["img2.jpg", "route"] == "Path_B"
    assert index.loc["img2.jpg", "det_conf_effective"] == 0.0
    assert bool(index.loc["img3.jpg", "is_ir_grayscale"]) is False

    failures = pd.read_parquet(artifacts / "failures.parquet")
    assert failures.loc[0, "reason"] == "missing_in_tar"

    for row in index.reset_index().itertuples(index=False):
        image = load_sample(artifacts, row.shard, row.key)
        assert image.size == (384, 384)
        assert image.mode == "RGB"

    report = run_qc(artifacts, manifest_path, expected_rows=4, verify_shards=True)
    assert report.passed, report.details

    second = run(config_path, resume=True)
    assert second.shards_skipped == 3
    assert second.shards_done == 0
    assert second.index_rows == 3
    assert second.failures == 1

    (artifacts / "train" / "shard-0000.tar").unlink()
    partial = run(config_path, resume=True)
    assert partial.shards_skipped == 2
    assert partial.shards_done == 1
    assert partial.index_rows == 3

    forced = run(config_path, resume=True, force=True)
    assert forced.shards_done == 3
    assert forced.index_rows == 3


def test_limit_uses_isolated_calibration_directory(tmp_path: Path) -> None:
    config_path, _, _ = _prepare_workspace(tmp_path)

    result = run(config_path, resume=True, limit=2)

    assert result.planned_rows == 2
    assert "calibration" in Path(result.artifacts_dir).parts
    assert "limit-2_splits-all" in Path(result.artifacts_dir).parts
