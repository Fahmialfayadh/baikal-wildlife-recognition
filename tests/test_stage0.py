"""Stage 0: join, camera clustering, group split, pruning, schema contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import load_config
from src.common.schema import validate_manifest
from src.stage0.cluster import (
    assign_camera_clusters,
    background_hash,
    cluster_hashes,
    extract_thumbnails,
    masked_thumbnail,
    representatives,
)
from src.stage0.manifest import (
    DEFAULT_PRUNE_RATIO,
    finalize,
    join_inputs,
    prune_keep,
    water_fill_keep,
)
from src.stage0.report import (
    build_cluster_diagnostics,
    build_split_summary,
    check_leakage,
    format_waterfall_report,
    verify_manifest_dod,
)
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


def test_representatives_deduplicates_short_bursts():
    df = pd.DataFrame(
        [
            {"image_name": "a0.jpg", "burst_group_id": "b1", "seq_idx": 0},
            {"image_name": "b0.jpg", "burst_group_id": "b2", "seq_idx": 1},
            {"image_name": "b1.jpg", "burst_group_id": "b2", "seq_idx": 2},
            {"image_name": "c0.jpg", "burst_group_id": "b3", "seq_idx": 3},
            {"image_name": "c1.jpg", "burst_group_id": "b3", "seq_idx": 4},
            {"image_name": "c2.jpg", "burst_group_id": "b3", "seq_idx": 5},
        ]
    )

    reps = representatives(df, per_group=3)

    assert reps.groupby("burst_group_id").size().to_dict() == {"b1": 1, "b2": 2, "b3": 3}
    assert reps["image_name"].is_unique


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


def test_water_fill_keep_exact_and_monotonic():
    assert water_fill_keep({}, 10) == {}
    assert water_fill_keep({"a": 5, "b": 10}, 0) == {"a": 0, "b": 0}
    assert water_fill_keep({"a": 5, "b": 10}, 50) == {"a": 5, "b": 10}

    counts = {
        "wolf": 144,
        "lynx": 302,
        "badger": 644,
        "hare": 1589,
        "boar": 1684,
        "bear": 5382,
        "deer": 7000,
        "no_animals": 9018,
    }
    target = round((1.0 - DEFAULT_PRUNE_RATIO) * sum(counts.values()))
    kept = water_fill_keep(counts, target)

    assert sum(kept.values()) == target
    for cls in ("wolf", "lynx", "badger", "hare", "boar"):
        assert kept[cls] == counts[cls]
    major = [kept[c] for c in ("bear", "deer", "no_animals")]
    assert max(major) - min(major) <= 1
    assert all(0 <= kept[k] <= counts[k] for k in counts)


def test_split_and_prune_rules():
    df = _synthetic_manifest()
    validate_manifest(df, CLASSES)

    share = df["split"].value_counts(normalize=True)
    assert 0.6 < share["train"] < 0.9 and share.get("val", 0) > 0 and share.get("test", 0) > 0

    train = df[df["split"] == "train"]
    low = (
        (train["class"] != "no_animals")
        & (train["detector_source"] == "mdv6_yolov10_e")
        & (train["max_animal_conf"] < 0.30)
    )
    assert not train.loc[low, "prune_keep"].any()

    eligible = train[~low]
    kept = train[train["prune_keep"]]
    assert len(kept) == round((1.0 - DEFAULT_PRUNE_RATIO) * len(eligible))

    tail = eligible[eligible["class"].isin(["wolf", "lynx", "badger", "hare", "boar"])]
    assert tail["prune_keep"].all()

    na = train[train["class"] == "no_animals"]
    na_kept = kept[kept["class"] == "no_animals"]
    if len(na) > len(na_kept):
        assert (na_kept["route_tau_015"] == "Path_A").sum() > 0
        assert (na_kept["route_tau_015"] == "Path_B").sum() > 0

    assert df.loc[df["split"] != "train", "keep"].all()
    for split_name in ("val", "test"):
        per_cls = df[df["split"] == split_name]["class"].value_counts()
        assert set(per_cls.index) == set(CLASSES)
        assert (per_cls >= 2).all()


def test_prune_heavy_tailed_bear_preserves_small_bursts():
    rows = []
    # 5 tail classes kept small enough to sit below tau_C.
    for cls, n in [("wolf", 20), ("lynx", 30), ("badger", 40), ("hare", 50), ("boar", 60)]:
        for i in range(n):
            rows.append(_row(f"{cls}_{i}.jpg", cls, f"{cls}_b{i % 5}"))
    # Heavy-tailed bear: 3 mega-bursts + 10 small bursts of 5 frames each.
    for idx, size in enumerate([400, 300, 250] + [5] * 10):
        for i in range(size):
            rows.append(_row(f"bear_b{idx}_{i}.jpg", "bear", f"bear_b{idx}", conf=0.5 + 0.4 * (i / max(size, 1))))
    # Balanced deer and no_animals (mix of Path_A and Path_B).
    for b in range(25):
        for i in range(40):
            rows.append(_row(f"deer_b{b}_{i}.jpg", "deer", f"deer_b{b}"))
    for b in range(25):
        for i in range(40):
            route = "Path_A" if i < 12 else "Path_B"
            rows.append(_row(f"na_b{b}_{i}.jpg", "no_animals", f"na_b{b}", route=route))

    df = pd.DataFrame(rows)
    df["seq_idx"] = np.arange(len(df))
    df["split"] = "train"
    df["max_animal_conf"] = df["max_animal_conf"].fillna(0.0)
    keep = prune_keep(df, prune_ratio=0.40)
    kept = df[keep]

    # Small bear bursts remain 100% intact; bear stays balanced with deer & no_animals.
    for idx in range(3, 13):
        assert len(kept[kept["burst_group_id"] == f"bear_b{idx}"]) == 5
    counts = kept["class"].value_counts()
    assert abs(counts["bear"] - counts["deer"]) <= 1
    assert abs(counts["bear"] - counts["no_animals"]) <= 1
    # Both Path_A (hard negatives) and Path_B (0-det) are preserved under 60/40 split.
    na_kept = kept[kept["class"] == "no_animals"]
    na_pa_kept = int((na_kept["route_tau_015"] == "Path_A").sum())
    na_pb_kept = int((na_kept["route_tau_015"] == "Path_B").sum())
    assert na_pa_kept > 0 and na_pb_kept > 0
    assert na_pa_kept + na_pb_kept == counts["no_animals"]


def test_prune_no_animals_preserves_path_b_when_path_a_exceeds_quota():
    rows = []
    # 5 small tail classes below tau_C + bear/deer/no_animals above tau_C.
    for cls, n in [("wolf", 10), ("lynx", 15), ("badger", 20), ("hare", 25), ("boar", 30)]:
        for i in range(n):
            rows.append(_row(f"{cls}_{i}.jpg", cls, f"{cls}_b{i % 3}"))
    for cls in ("bear", "deer"):
        for b in range(10):
            for i in range(40):
                rows.append(_row(f"{cls}_{b}_{i}.jpg", cls, f"{cls}_b{b}"))
    # no_animals has 500 Path_A (larger than class quota ~250) + 500 Path_B.
    for b in range(20):
        for i in range(25):
            rows.append(_row(f"na_a_{b}_{i}.jpg", "no_animals", f"na_a_b{b}", route="Path_A"))
            rows.append(_row(f"na_b_{b}_{i}.jpg", "no_animals", f"na_b_b{b}", route="Path_B"))

    df = pd.DataFrame(rows)
    df["seq_idx"] = np.arange(len(df))
    df["split"] = "train"
    df["max_animal_conf"] = df["max_animal_conf"].fillna(0.0)
    keep = prune_keep(df, prune_ratio=0.40)
    na_kept = df[keep & (df["class"] == "no_animals")]

    pa_kept = int((na_kept["route_tau_015"] == "Path_A").sum())
    pb_kept = int((na_kept["route_tau_015"] == "Path_B").sum())
    assert pa_kept == round(0.60 * len(na_kept))
    assert pb_kept == len(na_kept) - pa_kept
    assert pb_kept > 0


def test_split_rare_classes_with_multiclass_and_large_clusters():
    rows = []
    # wolf has one tiny cluster (3 frames) + one dominant cluster (>40%) + medium clusters.
    wolf_spec = [("cam_w_tiny", 3), ("cam_w0", 87), ("cam_w1", 25), ("cam_w2", 22), ("cam_w3", 35), ("cam_w4", 35)]
    for i, (cam, n) in enumerate(wolf_spec):
        for j in range(n):
            rows.append((_row(f"wolf_{i}_{j}.jpg", "wolf", f"wolf_b{i}"), cam))
    # hare has one tiny cluster (20 frames) + 3 bursts >15% each + medium clusters.
    hare_spec = [("cam_h_tiny", 20), ("cam_h0", 180), ("cam_h1", 170), ("cam_h2", 160), ("cam_h3", 90), ("cam_h4", 80), ("cam_w1", 50)]
    for i, (cam, n) in enumerate(hare_spec):
        for j in range(n):
            rows.append((_row(f"hare_{i}_{j}.jpg", "hare", f"hare_b{i}"), cam))
    # Remaining 6 classes spread across shared + dedicated cameras.
    for cls, total_cams in [("lynx", 6), ("badger", 6), ("boar", 8), ("bear", 10), ("deer", 12), ("no_animals", 12)]:
        for c in range(total_cams):
            cam = f"cam_{cls}_{c}" if c > 0 else "cam_w1"
            for j in range(25):
                rows.append((_row(f"{cls}_{c}_{j}.jpg", cls, f"{cls}_b{c}"), cam))

    stage1 = pd.DataFrame([r for r, _ in rows])
    cam_map = {r["image_name"]: cam for r, cam in rows}
    names = stage1["image_name"]
    df = join_inputs(
        pd.DataFrame({"image_name": names, "actual_tar": "x.tar"}),
        stage1,
        pd.DataFrame({"image_name": names, "tar_member_path": "x/" + names}),
    )
    df["camera_cluster_id"] = df["image_name"].map(cam_map)

    out = finalize(df, seed=42)
    validate_manifest(out, CLASSES)
    val_counts = out[out["split"] == "val"]["class"].value_counts()
    assert set(val_counts.index) == set(CLASSES)
    assert val_counts["wolf"] >= 20
    assert val_counts["hare"] >= 50


def test_finalize_rejects_missing_or_single_frame_eval_class():
    # wolf has only 1 camera cluster -> cannot appear in both train and val.
    rows = [_row(f"wolf_{i}.jpg", "wolf", f"wolf_b{i % 2}") for i in range(6)]
    for c in range(4):
        for i in range(6):
            rows.append(_row(f"deer_{c}_{i}.jpg", "deer", f"deer_b{c}"))
    stage1 = pd.DataFrame(rows)
    names = stage1["image_name"]
    df = join_inputs(
        pd.DataFrame({"image_name": names, "actual_tar": "x.tar"}),
        stage1,
        pd.DataFrame({"image_name": names, "tar_member_path": "x/" + names}),
    )
    df["camera_cluster_id"] = np.where(df["class"] == "wolf", "cam_only", df["burst_group_id"])
    with pytest.raises(ValueError, match="val"):
        finalize(df, seed=42)


def test_cluster_hashes_supports_complete_linkage():
    # Construct a chain of 5 hashes where adjacent Hamming distance is 4/64 = 0.0625,
    # while endpoints differ by 16/64 = 0.25.
    base = np.zeros((5, 64), dtype=bool)
    for i in range(1, 5):
        base[i, : 4 * i] = True
    avg_labels = cluster_hashes(base, threshold=0.15, method="average")
    comp_labels = cluster_hashes(base, threshold=0.15, method="complete")
    assert len(set(comp_labels)) >= len(set(avg_labels))
    assert len(set(comp_labels)) >= 2


def test_prune_never_touches_eval_rows():
    df = _synthetic_manifest()
    df["split"] = "test"
    assert prune_keep(df).all()


def test_stage0_report_helpers_reconcile_counts():
    df = _synthetic_manifest()
    summary = build_split_summary(df, CLASSES)
    totals = summary.loc["TOTAL"]

    assert int(totals["total"]) == len(df)
    assert int(totals["kept_total"]) == int(df["keep"].sum())
    assert int(totals["train_raw"]) - int(totals["drop_rescue"]) - int(totals["drop_gdpct"]) == int(
        totals["train_kept"]
    )

    waterfall = format_waterfall_report(df, summary, prune_ratio=DEFAULT_PRUNE_RATIO)
    assert "WATERFALL JUMLAH DATA" in waterfall
    assert "no_animals train breakdown" in waterfall

    burst_leak, cluster_overlap = check_leakage(df)
    assert burst_leak == 0 and cluster_overlap == 0

    diag = build_cluster_diagnostics(df, CLASSES)
    assert list(diag.index) == list(CLASSES)
    assert (diag["n_clusters"] >= 1).all()

    report = verify_manifest_dod(df, CLASSES)
    assert report.rows == len(df)


def test_test_split_fallback_swaps_to_larger_burst_for_two_burst_class():
    # After val takes 2 frames (cam_v), wolf has only 2 bursts left: sizes 1 and 11.
    rows = [
        (_row("w_val_0.jpg", "wolf", "wolf_bv"), "cam_v"),
        (_row("w_val_1.jpg", "wolf", "wolf_bv"), "cam_v"),
        (_row("w_small_0.jpg", "wolf", "wolf_bs"), "cam_t1"),
    ] + [(_row(f"w_big_{i}.jpg", "wolf", "wolf_bb"), "cam_t2") for i in range(11)]
    for c in range(5):
        for i in range(10):
            rows.append((_row(f"deer_{c}_{i}.jpg", "deer", f"deer_b{c}"), f"cam_d{c}"))

    stage1 = pd.DataFrame([r for r, _ in rows])
    cam_map = {r["image_name"]: cam for r, cam in rows}
    names = stage1["image_name"]
    df = join_inputs(
        pd.DataFrame({"image_name": names, "actual_tar": "x.tar"}),
        stage1,
        pd.DataFrame({"image_name": names, "tar_member_path": "x/" + names}),
    )
    df["camera_cluster_id"] = df["image_name"].map(cam_map)

    for seed in range(5):
        out = finalize(df, seed=seed)
        wolf_test = out[(out["class"] == "wolf") & (out["split"] == "test")]
        wolf_train = out[(out["class"] == "wolf") & (out["split"] == "train")]
        assert len(wolf_test) >= 2 and len(wolf_train) >= 1
