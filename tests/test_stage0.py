"""Stage 0: join, camera clustering, group split, pruning, schema contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.schema import validate_manifest
from src.stage0.cluster import (
    assign_camera_clusters,
    background_hash,
    extract_thumbnails,
    masked_thumbnail,
    representatives,
)
from src.stage0.manifest import finalize, join_inputs, prune_keep
from tests.fixtures.make_fixture import build_fixture_tar, pattern_image, solid_image

REPO_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "preprocess_v1.yaml"
CLASSES = load_config(REPO_CONFIG).classes


def _row(name, cls, burst, *, src="dataset_json", conf=0.9, route="Path_A", w=320, h=240):
    has_det = route == "Path_A"
    return {
        "image_name": name,
        "class": cls,
        "burst_group_id": burst,
        "width": w,
        "height": h,
        "detector_source": src,
        "animal_confs": [0.2, conf] if has_det else [],  # unsorted on purpose
        "animal_xyxy": [[0.0, 0.0, 0.1, 0.1], [0.4, 0.4, 0.6, 0.6]] if has_det else [],
        "max_animal_conf": conf if has_det else np.nan,
        "route_tau_015": route,
    }


def test_join_inputs_uses_actual_tar_and_sorts_confs():
    stage1 = pd.DataFrame([_row("a.jpg", "deer", "deer_b1"), _row("b.jpg", "deer", "deer_b1", route="Path_B"),
                           _row("gone.jpg", "deer", "deer_b1")])
    available = pd.DataFrame({"image_name": ["b.jpg", "a.jpg"], "actual_tar": ["deer_part00.tar"] * 2})
    meta = pd.DataFrame({"image_name": ["a.jpg", "b.jpg", "gone.jpg"],
                         "tar_member_path": ["deer/a.jpg", "deer/b.jpg", "deer/gone.jpg"]})

    df = join_inputs(available, stage1, meta)

    assert df["image_name"].tolist() == ["a.jpg", "b.jpg"]
    assert set(df["tar_file"]) == {"deer_part00.tar"}
    assert json.loads(df.at[0, "animal_confs"]) == [0.9, 0.2]
    assert json.loads(df.at[0, "animal_xyxy"])[0] == [0.4, 0.4, 0.6, 0.6]
    assert df.at[1, "max_animal_conf"] == 0.0


def test_masked_background_hash_ignores_animal():
    import io

    def jpeg(img):
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return buf.getvalue()

    scene = pattern_image((320, 240))
    with_animal = scene.copy()
    with_animal.paste(solid_image((80, 80), (255, 0, 0)), (120, 90))
    box = [[120 / 320, 90 / 240, 200 / 320, 170 / 240]]

    clean = background_hash([masked_thumbnail(jpeg(scene), box)])
    masked = background_hash([masked_thumbnail(jpeg(with_animal), box)])
    other = background_hash([masked_thumbnail(jpeg(solid_image((320, 240), 30)), [])])
    assert (clean != masked).mean() < (clean != other).mean()


def test_clusters_from_tar_end_to_end(tmp_path):
    scene_a = pattern_image((320, 240))
    scene_b = pattern_image((320, 240), grayscale=True).rotate(90)
    members = {f"deer/a{i}.jpg": scene_a for i in range(3)} | {f"deer/b{i}.jpg": scene_b for i in range(3)}
    build_fixture_tar(tmp_path / "deer.tar", members)

    rows = [_row(f"a{i}.jpg", "deer", "deer_b1") for i in range(3)] + [
        _row(f"b{i}.jpg", "deer", "deer_b2") for i in range(3)
    ]
    rows.append(_row("a9.jpg", "deer", "deer_b3"))  # not in tar -> own cluster
    stage1 = pd.DataFrame(rows)
    names = stage1["image_name"]
    df = join_inputs(
        pd.DataFrame({"image_name": names, "actual_tar": "deer.tar"}),
        stage1,
        pd.DataFrame({"image_name": names, "tar_member_path": "deer/" + names}),
    )

    reps = representatives(df, 3)
    assert len(reps) == 7
    thumbs = extract_thumbnails(reps, tmp_path, tmp_path / "cache", tmp_path / "scratch")
    assert (tmp_path / "cache" / "deer.tar.npz").exists()
    # second call is served from cache
    assert extract_thumbnails(reps, tmp_path / "nowhere", tmp_path / "cache", tmp_path).keys() == thumbs.keys()

    clusters = assign_camera_clusters(df, thumbs, threshold=0.25)
    by_burst = clusters.groupby(df["burst_group_id"]).nunique()
    assert (by_burst == 1).all()
    first = dict(zip(df["burst_group_id"], clusters))
    assert first["deer_b1"] != first["deer_b2"]
    assert first["deer_b3"].startswith("320x240_unk_")


def _synthetic_manifest() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    counts = {"deer": 60, "bear": 20, "no_animals": 30, "wolf": 8, "lynx": 6, "badger": 6, "hare": 6, "boar": 6}
    for cls, n_bursts in counts.items():
        for b in range(n_bursts):
            burst = f"{cls}_b{b:03d}"
            size = int(rng.integers(1, 40))
            for i in range(size):
                route = "Path_B" if cls == "no_animals" and i % 2 else "Path_A"
                src = "mdv6_yolov10_e" if i % 5 == 0 else "dataset_json"
                rows.append(_row(f"{burst}_{i}.jpg", cls, burst, src=src, conf=float(rng.uniform(0.15, 1.0)),
                                 route=route))
    stage1 = pd.DataFrame(rows)
    names = stage1["image_name"]
    df = join_inputs(
        pd.DataFrame({"image_name": names, "actual_tar": "x.tar"}),
        stage1,
        pd.DataFrame({"image_name": names, "tar_member_path": "x/" + names}),
    )
    # 25 fake cameras shared across classes
    camera = {b: f"320x240_c{k % 25:04d}" for k, b in enumerate(sorted(df["burst_group_id"].unique()))}
    df["camera_cluster_id"] = df["burst_group_id"].map(camera)
    return finalize(df, seed=42)


def test_split_and_prune_rules():
    df = _synthetic_manifest()
    validate_manifest(df, CLASSES)

    share = df["split"].value_counts(normalize=True)
    assert 0.6 < share["train"] < 0.9 and share.get("val", 0) > 0 and share.get("test", 0) > 0

    train = df[df["split"] == "train"]
    low = (train["class"] != "no_animals") & (train["detector_source"] == "mdv6_yolov10_e") & (
        train["max_animal_conf"] < 0.30
    )
    assert not train.loc[low, "prune_keep"].any()
    tail = train[train["class"].isin(["wolf", "lynx", "badger", "hare", "boar"]) & ~low]
    assert tail["prune_keep"].all()
    kept = train[train["prune_keep"]]
    assert kept[kept["class"] == "deer"].groupby("burst_group_id").size().max() <= 4
    assert kept[kept["class"] == "bear"].groupby("burst_group_id").size().max() <= 50
    na = train[train["class"] == "no_animals"]
    assert na.loc[na["route_tau_015"] == "Path_A", "prune_keep"].all()
    zero_det = kept[(kept["class"] == "no_animals") & (kept["route_tau_015"] == "Path_B")]
    assert zero_det.groupby("burst_group_id").size().max() <= 2
    assert df.loc[df["split"] != "train", "keep"].all()


def test_prune_never_touches_eval_rows():
    df = _synthetic_manifest()
    df["split"] = "test"
    assert prune_keep(df).all()
