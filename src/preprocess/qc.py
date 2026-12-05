"""Post-materialization QC checks and sample visualization helpers."""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

from src.common.schema import SchemaError, validate_index


@dataclass(frozen=True)
class QCReport:
    passed: bool
    checks: dict[str, bool]
    details: dict[str, str]


def run_qc(
    artifacts_dir: str | Path,
    manifest_path: str | Path,
    *,
    expected_rows: int | None = None,
    verify_shards: bool = True,
) -> QCReport:
    """Run reconciliation, leakage, schema, and shard integrity checks."""
    artifacts = Path(artifacts_dir)
    snapshot = yaml.safe_load((artifacts / "config_snapshot.yaml").read_text(encoding="utf-8"))
    classes = tuple(snapshot["classes"])
    output_size = int(snapshot["geometry"]["output_size"])

    index_df = pd.read_parquet(artifacts / "index.parquet")
    failures_df = pd.read_parquet(artifacts / "failures.parquet")
    manifest = pd.read_parquet(manifest_path)
    state = json.loads((artifacts / "_state" / "done_shards.json").read_text(encoding="utf-8"))
    state_total = sum(
        int(record["rows"]) + int(record["failures"]) for record in state["shards"].values()
    )

    checks: dict[str, bool] = {}
    details: dict[str, str] = {}

    def record(name: str, passed: bool, detail: str = "") -> None:
        checks[name] = bool(passed)
        details[name] = detail

    total = len(index_df) + len(failures_df)
    record(
        "row_reconciliation",
        total == state_total,
        f"index+failures={total}, state={state_total}",
    )
    if expected_rows is not None:
        record(
            "expected_rows",
            total == expected_rows,
            f"index+failures={total}, expected={expected_rows}",
        )

    record(
        "unique_image_name",
        bool(index_df["image_name"].is_unique),
        f"rows={len(index_df)}, unique={index_df['image_name'].nunique()}",
    )

    try:
        validate_index(index_df, classes)
        record("index_schema", True, "validate_index passed")
    except SchemaError as exc:
        record("index_schema", False, str(exc))

    burst_split = index_df.groupby("burst_group_id")["split"].nunique()
    leaking_bursts = burst_split[burst_split > 1]
    record(
        "burst_leakage",
        leaking_bursts.empty,
        f"leaking bursts={len(leaking_bursts)}",
    )

    train_clusters = set(index_df.loc[index_df["split"] == "train", "camera_cluster_id"])
    val_clusters = set(index_df.loc[index_df["split"] == "val", "camera_cluster_id"])
    overlap = train_clusters & val_clusters
    record(
        "location_disjoint_val",
        not overlap,
        f"train={len(train_clusters)}, val={len(val_clusters)}, overlap={len(overlap)}",
    )

    merged = index_df[["image_name", "class", "split"]].merge(
        manifest[["image_name", "class", "split"]],
        on="image_name",
        how="left",
        suffixes=("", "_manifest"),
    )
    labels_ok = (
        merged["class_manifest"].notna().all()
        and (merged["class"] == merged["class_manifest"]).all()
        and (merged["split"] == merged["split_manifest"]).all()
    )
    record("labels_match_manifest", labels_ok, f"merged_rows={len(merged)}")

    shard_rels = sorted(set(index_df["shard"]) | set(state["shards"]))
    shards_exist = all((artifacts / str(rel)).is_file() for rel in shard_rels)
    record("shards_exist", bool(shards_exist), f"shards={len(shard_rels)}")

    if verify_shards:
        shards_ok, shard_detail = _verify_shards(artifacts, index_df, output_size, shard_rels)
        record("shard_members", shards_ok, shard_detail)

    return QCReport(passed=all(checks.values()), checks=checks, details=details)


def load_sample(artifacts_dir: str | Path, shard: str, key: str) -> Image.Image:
    """Read one sample image back from a materialized shard."""
    shard_path = Path(artifacts_dir) / shard
    with tarfile.open(shard_path, mode="r:") as archive:
        member = archive.getmember(f"{key}.jpg")
        payload = archive.extractfile(member)
        if payload is None:
            raise FileNotFoundError(f"{key}.jpg not readable in {shard_path}")
        with Image.open(io.BytesIO(payload.read())) as image:
            return image.convert("RGB")


def plot_samples(
    artifacts_dir: str | Path,
    index_df: pd.DataFrame,
    *,
    n_per_group: int = 2,
    max_groups: int = 8,
):
    """Plot a small class/path grid; returns the matplotlib figure."""
    import matplotlib.pyplot as plt

    groups = list(index_df.groupby(["class", "route"], sort=True))[:max_groups]
    if not groups:
        raise ValueError("index has no rows to plot")

    figure, axes = plt.subplots(
        len(groups),
        n_per_group,
        figsize=(3 * n_per_group, 3 * len(groups)),
        squeeze=False,
    )
    for row_index, ((class_name, route), group) in enumerate(groups):
        sample = group.head(n_per_group)
        for column_index in range(n_per_group):
            axis = axes[row_index][column_index]
            axis.axis("off")
            if column_index >= len(sample):
                continue
            record = sample.iloc[column_index]
            image = load_sample(artifacts_dir, record["shard"], record["key"])
            axis.imshow(image)
            axis.set_title(f"{class_name} | {route}", fontsize=8)
    figure.tight_layout()
    return figure


def _verify_shards(
    artifacts_dir: Path,
    index_df: pd.DataFrame,
    output_size: int,
    shard_rels: list[str],
) -> tuple[bool, str]:
    problems: list[str] = []
    for shard_rel in shard_rels:
        group = index_df.loc[index_df["shard"] == shard_rel]
        expected = set(group["key"].astype(str))
        seen_jpg: set[str] = set()
        seen_json: set[str] = set()

        with tarfile.open(artifacts_dir / str(shard_rel), mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                stem, _, extension = name.rpartition(".")
                if extension == "jpg":
                    payload = archive.extractfile(member)
                    if payload is None:
                        problems.append(f"{shard_rel}:{name} unreadable")
                        continue
                    with Image.open(io.BytesIO(payload.read())) as image:
                        if image.size != (output_size, output_size):
                            problems.append(f"{shard_rel}:{name} size={image.size}")
                        if image.mode != "RGB":
                            problems.append(f"{shard_rel}:{name} mode={image.mode}")
                    seen_jpg.add(stem)
                elif extension == "json":
                    seen_json.add(stem)

        missing = expected - seen_jpg
        if missing:
            problems.append(f"{shard_rel}: missing {len(missing)} jpg keys")
        if seen_jpg != seen_json:
            problems.append(f"{shard_rel}: jpg/json key mismatch")

        if len(problems) >= 5:
            break

    detail = "; ".join(problems[:5]) if problems else "all shards verified"
    return not problems, detail
