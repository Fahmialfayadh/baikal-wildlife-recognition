"""WebDataset-style shard planning, writing, and resume state."""

from __future__ import annotations

import io
import json
import math
import os
import tarfile
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.io import atomic_copy, atomic_write_json, atomic_write_parquet, sha256_file
from src.common.schema import INDEX_REQUIRED_COLUMNS

INDEX_COLUMNS = INDEX_REQUIRED_COLUMNS + ("bbox_xyxy",)
FAILURE_COLUMNS = ("image_name", "tar_file", "reason", "detail")
_TAR_MEMBER_MODE = 0o644


@dataclass(frozen=True)
class ShardSpec:
    split: str
    shard_id: int
    relative_path: str
    expected_rows: int


@dataclass(frozen=True)
class ShardOutcome:
    split: str
    shard_id: int
    rows: int
    failures: int
    bytes: int
    sha256: str


def plan_shards(
    kept: pd.DataFrame,
    images_per_shard: int,
) -> tuple[list[ShardSpec], dict[str, ShardSpec]]:
    """Assign every kept image to a deterministic shard by ``crc32(image_name)``."""
    if images_per_shard <= 0:
        raise ValueError(f"images_per_shard must be positive: {images_per_shard}")

    specs: list[ShardSpec] = []
    assignment: dict[str, ShardSpec] = {}

    for split in sorted(kept["split"].unique()):
        group = kept.loc[kept["split"] == split]
        count = len(group)
        n_shards = max(1, math.ceil(count / images_per_shard))
        names = group["image_name"].tolist()
        shard_ids = [zlib.crc32(name.encode("utf-8")) % n_shards for name in names]
        counts = Counter(shard_ids)

        split_specs: dict[int, ShardSpec] = {}
        for shard_id in range(n_shards):
            spec = ShardSpec(
                split=str(split),
                shard_id=shard_id,
                relative_path=f"{split}/shard-{shard_id:04d}.tar",
                expected_rows=counts.get(shard_id, 0),
            )
            specs.append(spec)
            split_specs[shard_id] = spec

        for name, shard_id in zip(names, shard_ids):
            assignment[str(name)] = split_specs[shard_id]

    return specs, assignment


def index_part_path(artifacts_dir: Path, spec: ShardSpec) -> Path:
    return artifacts_dir / "_parts" / f"index.part-{spec.split}-{spec.shard_id:04d}.parquet"


def failures_part_path(artifacts_dir: Path, spec: ShardSpec) -> Path:
    return artifacts_dir / "_parts" / f"failures.part-{spec.split}-{spec.shard_id:04d}.parquet"


def remove_shard_artifacts(artifacts_dir: Path, spec: ShardSpec) -> None:
    for path in (
        artifacts_dir / spec.relative_path,
        index_part_path(artifacts_dir, spec),
        failures_part_path(artifacts_dir, spec),
    ):
        path.unlink(missing_ok=True)


class ShardState:
    """Persistent ``done_shards.json`` used to skip completed shards on resume."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.path = artifacts_dir / "_state" / "done_shards.json"
        self.data: dict[str, Any] = {"schema": 1, "shards": {}}
        self.load()

    def load(self) -> None:
        if not self.path.is_file():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema") != 1:
            raise RuntimeError(f"Unsupported shard state schema in {self.path}")
        self.data = payload

    def save(self) -> None:
        atomic_write_json(self.path, self.data)

    def record(self, spec: ShardSpec) -> dict[str, Any] | None:
        return self.data["shards"].get(spec.relative_path)

    def is_complete(
        self,
        spec: ShardSpec,
        *,
        config_hash: str,
        manifest_sha256: str,
    ) -> bool:
        record = self.record(spec)
        if record is None:
            return False
        if record.get("config_hash") != config_hash:
            return False
        if record.get("manifest_sha256") != manifest_sha256:
            return False
        if int(record.get("rows", -1)) + int(record.get("failures", -1)) != spec.expected_rows:
            return False

        shard_path = self.artifacts_dir / spec.relative_path
        if not shard_path.is_file() or shard_path.stat().st_size != int(record.get("bytes", -1)):
            return False
        if not index_part_path(self.artifacts_dir, spec).is_file():
            return False
        if not failures_part_path(self.artifacts_dir, spec).is_file():
            return False
        return True

    def mark(
        self,
        spec: ShardSpec,
        *,
        sha256: str,
        nbytes: int,
        rows: int,
        failures: int,
        config_hash: str,
        manifest_sha256: str,
    ) -> None:
        self.data["shards"][spec.relative_path] = {
            "sha256": sha256,
            "bytes": nbytes,
            "rows": rows,
            "failures": failures,
            "config_hash": config_hash,
            "manifest_sha256": manifest_sha256,
        }

    def clear(self, spec: ShardSpec) -> None:
        self.data["shards"].pop(spec.relative_path, None)

    def reset(self) -> None:
        self.data = {"schema": 1, "shards": {}}
        self.save()


class ShardWriter:
    """Write one WebDataset tar locally, then publish it atomically."""

    def __init__(
        self,
        spec: ShardSpec,
        artifacts_dir: Path,
        scratch_dir: Path,
        config_hash: str,
        manifest_sha256: str,
    ) -> None:
        self.spec = spec
        self.artifacts_dir = artifacts_dir
        self.config_hash = config_hash
        self.manifest_sha256 = manifest_sha256
        self.scratch_path = (
            scratch_dir / "shards" / f"{spec.split}-{spec.shard_id:04d}.tar.tmp"
        )
        self.scratch_path.parent.mkdir(parents=True, exist_ok=True)

        self._tar = tarfile.open(self.scratch_path, mode="w", format=tarfile.USTAR_FORMAT)
        self._keys: set[str] = set()
        self._index_rows: list[dict[str, Any]] = []
        self._failure_rows: list[dict[str, Any]] = []
        self._finalized = False

    def add(
        self,
        key: str,
        image_bytes: bytes,
        meta: dict[str, Any],
        index_row: dict[str, Any],
    ) -> None:
        if key in self._keys:
            raise ValueError(f"duplicate key {key!r} in shard {self.spec.relative_path}")
        self._keys.add(key)

        self._add_member(f"{key}.jpg", image_bytes)
        payload = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
        self._add_member(f"{key}.json", payload)
        self._index_rows.append(index_row)

    def add_failure(self, image_name: str, tar_file: str, reason: str, detail: str) -> None:
        self._failure_rows.append(
            {
                "image_name": image_name,
                "tar_file": tar_file,
                "reason": reason,
                "detail": detail[:500],
            }
        )

    def finalize(self, state: ShardState) -> ShardOutcome:
        if self._finalized:
            raise RuntimeError(f"shard already finalized: {self.spec.relative_path}")
        self._finalized = True

        self._tar.close()
        with open(self.scratch_path, "rb+") as handle:
            os.fsync(handle.fileno())

        nbytes = self.scratch_path.stat().st_size
        digest = sha256_file(self.scratch_path)
        atomic_copy(self.scratch_path, self.artifacts_dir / self.spec.relative_path)

        index_df = pd.DataFrame(self._index_rows, columns=list(INDEX_COLUMNS))
        index_df["bbox_xyxy"] = index_df["bbox_xyxy"].astype("string")
        atomic_write_parquet(index_df, index_part_path(self.artifacts_dir, self.spec))

        failures_df = pd.DataFrame(self._failure_rows, columns=list(FAILURE_COLUMNS))
        atomic_write_parquet(failures_df, failures_part_path(self.artifacts_dir, self.spec))

        state.mark(
            self.spec,
            sha256=digest,
            nbytes=nbytes,
            rows=len(self._index_rows),
            failures=len(self._failure_rows),
            config_hash=self.config_hash,
            manifest_sha256=self.manifest_sha256,
        )
        state.save()
        self.scratch_path.unlink(missing_ok=True)

        return ShardOutcome(
            split=self.spec.split,
            shard_id=self.spec.shard_id,
            rows=len(self._index_rows),
            failures=len(self._failure_rows),
            bytes=nbytes,
            sha256=digest,
        )

    def _add_member(self, arcname: str, payload: bytes) -> None:
        info = tarfile.TarInfo(name=arcname)
        info.size = len(payload)
        info.mtime = 0
        info.mode = _TAR_MEMBER_MODE
        info.uid = 0
        info.gid = 0
        info.uname = ""
        info.gname = ""

        self._tar.addfile(info, io.BytesIO(payload))
