"""Materialize Stage 0 rows into resized image shards plus tabular artifacts."""

from __future__ import annotations

import io
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image

from src.common.config import Config, config_snapshot, load_config
from src.common.io import (
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_text,
    sha256_file,
)
from src.common.paths import resolve_paths
from src.common.schema import validate_index, validate_manifest
from src.data.features import compute_quality_features
from src.data.geometry import (
    crop_with_box,
    expand_box,
    parse_boxes,
    parse_confs,
    resize_square,
    select_dominant_index,
    strip_bottom,
)
from src.data.tar_io import TarStreamError, for_each_member
from src.preprocess.shard_writer import (
    FAILURE_COLUMNS,
    INDEX_COLUMNS,
    ShardState,
    ShardSpec,
    ShardWriter,
    failures_part_path,
    index_part_path,
    plan_shards,
    remove_shard_artifacts,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MaterializeResult:
    artifacts_dir: str
    dry_run: bool
    planned_rows: int
    processed_rows: int
    index_rows: int
    failures: int
    shards_total: int
    shards_done: int
    shards_skipped: int
    fallback_path_b: int


@dataclass
class _RouteStats:
    fallback_path_b: int = 0


def run(
    config_path: str | Path,
    *,
    resume: bool = True,
    force: bool = False,
    limit: int | None = None,
    splits: list[str] | None = None,
    dry_run: bool = False,
) -> MaterializeResult:
    """Materialize kept manifest rows into WebDataset shards.

    Shards are written to local scratch first and published atomically to
    ``paths.out_dir`` (or ``scratch/artifacts`` when ``runtime.upload`` is off).
    """
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    artifacts_dir = paths.out_dir if cfg.runtime.upload else paths.scratch / "artifacts"
    if limit is not None or splits:
        label = f"limit-{limit if limit is not None else 'all'}"
        split_label = "-".join(sorted(splits)) if splits else "all"
        artifacts_dir = artifacts_dir / "calibration" / f"{label}_splits-{split_label}"

    manifest = pd.read_parquet(paths.manifest)
    validate_manifest(manifest, cfg.classes)

    kept = manifest.loc[manifest["keep"].astype(bool)].copy()
    if splits:
        unknown = sorted(set(splits) - set(kept["split"].unique()))
        if unknown:
            LOGGER.warning("splits not present after filtering: %s", unknown)
        kept = kept.loc[kept["split"].isin(splits)]
    if limit is not None:
        kept = kept.sort_values("image_name", kind="mergesort").head(limit)
    kept = kept.sort_values(["split", "image_name"], kind="mergesort").reset_index(drop=True)
    if kept.empty:
        raise ValueError("no manifest rows selected for materialization")

    specs, assignment = plan_shards(kept, cfg.shards.images_per_shard)

    if dry_run:
        return MaterializeResult(
            artifacts_dir=str(artifacts_dir),
            dry_run=True,
            planned_rows=len(kept),
            processed_rows=0,
            index_rows=0,
            failures=0,
            shards_total=len(specs),
            shards_done=0,
            shards_skipped=0,
            fallback_path_b=0,
        )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    paths.scratch.mkdir(parents=True, exist_ok=True)

    manifest_sha256 = sha256_file(paths.manifest)
    state = ShardState(artifacts_dir)
    if force:
        LOGGER.info("force=True: clearing shard state and artifacts")
        for spec in specs:
            remove_shard_artifacts(artifacts_dir, spec)
        state.reset()

    pending_specs: list[ShardSpec] = []
    skipped = 0
    for spec in specs:
        if resume and state.is_complete(
            spec,
            config_hash=cfg.config_hash,
            manifest_sha256=manifest_sha256,
        ):
            skipped += 1
        else:
            remove_shard_artifacts(artifacts_dir, spec)
            state.clear(spec)
            pending_specs.append(spec)

    valid_paths = {spec.relative_path for spec in specs}
    stale = [rel for rel in state.data["shards"] if rel not in valid_paths]
    if stale:
        LOGGER.warning("dropping stale shard state entries: %s", stale)
        for rel in stale:
            state.data["shards"].pop(rel, None)
    state.save()

    pending_paths = {spec.relative_path for spec in pending_specs}
    work = kept.loc[kept["image_name"].map(lambda name: assignment[str(name)].relative_path).isin(pending_paths)]
    LOGGER.info(
        "planned=%d processed=%d skipped_shards=%d pending_shards=%d",
        len(kept),
        len(work),
        skipped,
        len(pending_specs),
    )

    writers: dict[str, ShardWriter] = {
        spec.relative_path: ShardWriter(
            spec,
            artifacts_dir,
            paths.scratch,
            cfg.config_hash,
            manifest_sha256,
        )
        for spec in pending_specs
    }
    route_stats = _RouteStats()

    _process_rows(
        work,
        cfg=cfg,
        paths=paths,
        assignment=assignment,
        writers=writers,
        route_stats=route_stats,
    )

    outcomes = [writer.finalize(state) for writer in writers.values()]

    index_df, failures_df = _merge_parts(artifacts_dir, specs)
    if len(index_df) + len(failures_df) != len(kept):
        raise RuntimeError(
            "reconciliation failed: "
            f"index({len(index_df)}) + failures({len(failures_df)}) != kept({len(kept)})"
        )
    if not index_df.empty:
        validate_index(index_df, cfg.classes)

    atomic_write_parquet(index_df, artifacts_dir / "index.parquet")
    atomic_write_parquet(failures_df, artifacts_dir / "failures.parquet")
    atomic_write_text(
        artifacts_dir / "config_snapshot.yaml",
        yaml.safe_dump(config_snapshot(cfg), sort_keys=False),
    )

    result = MaterializeResult(
        artifacts_dir=str(artifacts_dir),
        dry_run=False,
        planned_rows=len(kept),
        processed_rows=len(work),
        index_rows=len(index_df),
        failures=len(failures_df),
        shards_total=len(specs),
        shards_done=len(outcomes),
        shards_skipped=skipped,
        fallback_path_b=route_stats.fallback_path_b,
    )
    atomic_write_json(artifacts_dir / "metrics.json", asdict(result))
    LOGGER.info(
        "done: index=%d failures=%d shards_written=%d shards_skipped=%d",
        result.index_rows,
        result.failures,
        result.shards_done,
        result.shards_skipped,
    )
    return result


def _process_rows(
    work: pd.DataFrame,
    *,
    cfg: Config,
    paths: Any,
    assignment: dict[str, ShardSpec],
    writers: dict[str, ShardWriter],
    route_stats: _RouteStats,
) -> None:
    if work.empty:
        return

    class_map = {name: index for index, name in enumerate(cfg.classes)}
    handled_total = 0

    for tar_file, group in work.groupby("tar_file", sort=True):
        members = {str(row["tar_member_path"]): row for row in group.to_dict("records")}
        handled: set[str] = set()
        handler = _make_handler(
            members=members,
            assignment=assignment,
            writers=writers,
            cfg=cfg,
            class_map=class_map,
            handled=handled,
            route_stats=route_stats,
        )

        tar_name = str(tar_file)
        if Path(tar_name).name != tar_name:
            _record_group_failure(
                members, writers, assignment, tar_name, "invalid_tar_path", tar_name
            )
            continue

        tar_path = paths.data_dir / tar_name
        LOGGER.info("reading %s (%d wanted)", tar_path, len(members))
        if not tar_path.is_file():
            _record_group_failure(
                members, writers, assignment, tar_name, "tar_not_found", str(tar_path)
            )
            continue

        try:
            stats = for_each_member(
                tar_path,
                set(members),
                handler,
                local_fallback_dir=paths.scratch / "tars",
            )
        except TarStreamError as exc:
            for name, row in members.items():
                if name not in handled:
                    _writer_for(row, assignment, writers).add_failure(
                        row["image_name"], tar_name, "tar_stream_error", str(exc)
                    )
            LOGGER.error("tar failed: %s (%s)", tar_path, exc)
            continue

        for name in stats.missing:
            row = members[name]
            _writer_for(row, assignment, writers).add_failure(
                row["image_name"], tar_name, "missing_in_tar", name
            )

        handled_total += len(handled)
        LOGGER.info("progress: %d/%d images handled", handled_total, len(work))


def _make_handler(
    *,
    members: dict[str, dict[str, Any]],
    assignment: dict[str, ShardSpec],
    writers: dict[str, ShardWriter],
    cfg: Config,
    class_map: dict[str, int],
    handled: set[str],
    route_stats: _RouteStats,
):
    def handle(member_name: str, payload: bytes) -> None:
        row = members.get(member_name)
        if row is None:
            return
        handled.add(member_name)
        writer = _writer_for(row, assignment, writers)
        tar_name = str(row["tar_file"])

        try:
            image = _decode_image(payload)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            writer.add_failure(row["image_name"], tar_name, "decode_error", str(exc))
            return

        try:
            index_row, meta, encoded = _transform(
                image,
                row,
                cfg=cfg,
                class_map=class_map,
                shard=assignment[str(row["image_name"])],
                route_stats=route_stats,
            )
        except (OSError, ValueError) as exc:
            writer.add_failure(row["image_name"], tar_name, "transform_error", str(exc))
            return

        writer.add(Path(str(row["image_name"])).stem, encoded, meta, index_row)

    return handle


def _transform(
    image: Image.Image,
    row: dict[str, Any],
    *,
    cfg: Config,
    class_map: dict[str, int],
    shard: ShardSpec,
    route_stats: _RouteStats,
) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    image = image.convert("RGB")
    boxes = parse_boxes(row["animal_xyxy"])
    confs = parse_confs(row["animal_confs"])
    floor = cfg.geometry.route_conf_floor
    num_detections = sum(
        1
        for box, conf in zip(boxes, confs)
        if conf >= floor and box.is_valid()
    )

    selected = None
    if str(row["route_tau_015"]) == "Path_A":
        selected = select_dominant_index(boxes, confs, floor)
        if selected is None:
            route_stats.fallback_path_b += 1

    if selected is not None:
        box = boxes[selected]
        crop = crop_with_box(image, expand_box(box, cfg.geometry.path_a_margin))
        output = resize_square(
            crop,
            cfg.geometry.output_size,
            mode=cfg.geometry.resize_mode.path_a,
            pad_value=cfg.geometry.pad_value,
        )
        det_conf_raw = confs[selected]
        det_conf_effective = det_conf_raw
        is_path_a = True
        bbox = box
    else:
        frame = strip_bottom(image, cfg.geometry.path_b_bottom_strip)
        output = resize_square(
            frame,
            cfg.geometry.output_size,
            mode=cfg.geometry.resize_mode.path_b,
            pad_value=cfg.geometry.pad_value,
        )
        det_conf_raw = _safe_float(row["max_animal_conf"])
        det_conf_effective = 0.0
        is_path_a = False
        bbox = None

    features = compute_quality_features(
        image,
        box=bbox,
        num_detections=num_detections,
        is_path_a=is_path_a,
        det_conf_raw=det_conf_raw,
        det_conf_effective=det_conf_effective,
        sharpness_size=cfg.features.sharpness_size,
        ir_saturation_threshold=cfg.features.ir_saturation_threshold,
    )

    bbox_list = (
        [float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)]
        if bbox is not None
        else None
    )
    index_row = {
        "image_name": str(row["image_name"]),
        "class": str(row["class"]),
        "class_idx": class_map[str(row["class"])],
        "split": str(row["split"]),
        "route": "Path_A" if is_path_a else "Path_B",
        "shard": shard.relative_path,
        "key": Path(str(row["image_name"])).stem,
        "det_conf_raw": features.det_conf_raw,
        "det_conf_effective": features.det_conf_effective,
        "is_path_a": features.is_path_a,
        "bbox_area_ratio": features.bbox_area_ratio,
        "bbox_aspect_ratio": features.bbox_aspect_ratio,
        "bbox_edge_margin": features.bbox_edge_margin,
        "is_ir_grayscale": features.is_ir_grayscale,
        "mean_luminance": features.mean_luminance,
        "laplacian_sharpness": features.laplacian_sharpness,
        "local_contrast": features.local_contrast,
        "feature_valid": features.feature_valid,
        "burst_group_id": str(row["burst_group_id"]),
        "camera_cluster_id": str(row["camera_cluster_id"]),
        "config_hash": cfg.config_hash,
        "bbox_xyxy": json.dumps(bbox_list) if bbox_list is not None else None,
    }
    meta = dict(index_row)
    meta["bbox_xyxy"] = bbox_list

    return index_row, meta, _encode_image(output, cfg)


def _decode_image(payload: bytes) -> Image.Image:
    with Image.open(io.BytesIO(payload)) as opened:
        opened.load()
        return opened.convert("RGB")


def _encode_image(image: Image.Image, cfg: Config) -> bytes:
    buffer = io.BytesIO()
    if cfg.encoding.format == "jpeg":
        image.save(buffer, format="JPEG", quality=cfg.encoding.quality)
    else:
        image.save(buffer, format="WEBP", quality=cfg.encoding.quality, method=4)
    return buffer.getvalue()


def _writer_for(
    row: dict[str, Any],
    assignment: dict[str, ShardSpec],
    writers: dict[str, ShardWriter],
) -> ShardWriter:
    spec = assignment[str(row["image_name"])]
    return writers[spec.relative_path]


def _record_group_failure(
    members: dict[str, dict[str, Any]],
    writers: dict[str, ShardWriter],
    assignment: dict[str, ShardSpec],
    tar_name: str,
    reason: str,
    detail: str,
) -> None:
    for row in members.values():
        _writer_for(row, assignment, writers).add_failure(
            row["image_name"], tar_name, reason, detail
        )


def _merge_parts(
    artifacts_dir: Path,
    specs: list[ShardSpec],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    index_frames: list[pd.DataFrame] = []
    failure_frames: list[pd.DataFrame] = []
    for spec in specs:
        index_path = index_part_path(artifacts_dir, spec)
        if index_path.is_file():
            frame = pd.read_parquet(index_path)
            if not frame.empty:
                index_frames.append(frame)

        failure_path = failures_part_path(artifacts_dir, spec)
        if failure_path.is_file():
            frame = pd.read_parquet(failure_path)
            if not frame.empty:
                failure_frames.append(frame)

    index_df = (
        pd.concat(index_frames, ignore_index=True)
        if index_frames
        else pd.DataFrame(columns=list(INDEX_COLUMNS))
    )
    failures_df = (
        pd.concat(failure_frames, ignore_index=True)
        if failure_frames
        else pd.DataFrame(columns=list(FAILURE_COLUMNS))
    )
    return index_df, failures_df


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default
