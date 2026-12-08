"""Approximate camera identity (``camera_cluster_id``) from background pHash.

Per ``burst_group_id`` we read 1-3 representative frames, mask the Stage 1
animal boxes, average the masked grayscale thumbnails into one background,
hash it (pHash, 64 bit) and cluster the hashes per resolution with average
linkage on Hamming distance. The cluster id is propagated to every frame of
the burst, so one burst always maps to one camera cluster.
"""

from __future__ import annotations

import io
import logging
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.fft import dct
from scipy.spatial.distance import pdist

from src.data.geometry import expand_box, parse_boxes
from src.data.tar_io import for_each_member

LOGGER = logging.getLogger(__name__)

GRID = 32
HASH_SIZE = 8
BOX_MARGIN = 0.10


def representatives(df: pd.DataFrame, per_group: int = 3) -> pd.DataFrame:
    """Pick first / middle / last frame (by ``seq_idx``) of every burst."""
    rows = []
    for _, group in df.sort_values("seq_idx").groupby("burst_group_id", sort=True):
        n = len(group)
        positions = sorted({round(i * (n - 1) / max(per_group - 1, 1)) for i in range(per_group)})
        rows.append(group.iloc[positions[:per_group]])
    return pd.concat(rows, ignore_index=True) if rows else df.iloc[0:0]


def masked_thumbnail(data: bytes, boxes: object) -> np.ndarray:
    """Return a ``GRID x GRID`` grayscale thumbnail with animal boxes set to NaN."""
    with Image.open(io.BytesIO(data)) as img:
        img.draft("L", (GRID * 8, GRID * 8))  # fast JPEG downscale on decode
        gray = img.convert("L").resize((GRID, GRID), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32).copy()
    for box in parse_boxes(boxes):
        box = expand_box(box, BOX_MARGIN)
        x0, y0 = math.floor(box.x0 * GRID), math.floor(box.y0 * GRID)
        x1, y1 = math.ceil(box.x1 * GRID), math.ceil(box.y1 * GRID)
        arr[y0:y1, x0:x1] = np.nan
    return arr


def background_hash(thumbs: list[np.ndarray]) -> np.ndarray:
    """pHash of the NaN-aware mean of masked thumbnails (64 booleans)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN cells
        mean = np.nanmean(np.stack(thumbs), axis=0)
        fill = np.nanmean(mean)
    mean = np.where(np.isnan(mean), 0.0 if np.isnan(fill) else fill, mean)
    coeffs = dct(dct(mean, axis=0, norm="ortho"), axis=1, norm="ortho")[:HASH_SIZE, :HASH_SIZE]
    return (coeffs > np.median(coeffs)).ravel()


def cluster_hashes(
    hashes: np.ndarray,
    threshold: float,
    *,
    method: str = "average",
) -> np.ndarray:
    """Hierarchical clusters on normalized Hamming distance, labels from 0."""
    if len(hashes) == 1:
        return np.zeros(1, dtype=int)
    tree = linkage(pdist(hashes, metric="hamming"), method=method)
    return fcluster(tree, t=threshold, criterion="distance") - 1


def extract_thumbnails(
    reps: pd.DataFrame,
    data_dir: Path,
    cache_dir: Path,
    scratch: Path,
) -> dict[str, np.ndarray]:
    """Read representative frames tar by tar; cache per tar so Colab can resume."""
    thumbs: dict[str, np.ndarray] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)

    for tar_file, group in reps.groupby("tar_file", sort=True):
        wanted = set(group["image_name"])
        cache_path = cache_dir / f"{tar_file}.npz"
        cached: dict[str, np.ndarray] = {}
        missing: set[str] = set()
        if cache_path.exists():
            with np.load(cache_path) as npz:
                cached = dict(zip(npz["names"].tolist(), npz["thumbs"]))
                missing = set(npz["missing"].tolist())
        if wanted <= set(cached) | missing:
            thumbs.update({name: cached[name] for name in wanted if name in cached})
            continue

        members = {
            str(row.tar_member_path): (row.image_name, row.animal_xyxy)
            for row in group.itertuples(index=False)
        }

        def handler(name: str, data: bytes) -> None:
            image_name, boxes = members[name]
            try:
                cached[image_name] = masked_thumbnail(data, boxes)
            except Exception as exc:  # corrupt JPEG: burst falls back to fewer frames
                LOGGER.warning("skip %s: %s", image_name, exc)

        tar_path = data_dir / str(tar_file)
        if not tar_path.is_file():
            LOGGER.warning("tar not found, bursts fall back to own cluster: %s", tar_path)
            continue
        LOGGER.info("reading %s (%d frames)", tar_path, len(members))
        stats = for_each_member(tar_path, set(members), handler, local_fallback_dir=scratch / "tars")
        if stats.missing:
            LOGGER.warning("%s: %d members missing", tar_file, len(stats.missing))
        # remember unreadable frames so a resumed run does not stream the tar again
        missing |= wanted - set(cached)

        names = sorted(cached)
        tmp = cache_path.with_name(cache_path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            names=np.array(names),
            missing=np.array(sorted(missing)),
            thumbs=np.stack([cached[n] for n in names]) if names else np.zeros((0, GRID, GRID)),
        )
        tmp.replace(cache_path)
        thumbs.update({name: cached[name] for name in wanted if name in cached})

    return thumbs


def assign_camera_clusters(
    df: pd.DataFrame,
    thumbs: dict[str, np.ndarray],
    *,
    per_group: int = 3,
    threshold: float = 0.25,
    method: str = "average",
) -> pd.Series:
    """Return ``camera_cluster_id`` per row of ``df`` (format ``<W>x<H>_cNNNN``)."""
    reps = representatives(df, per_group)
    burst_res = df.groupby("burst_group_id")[["width", "height"]].first()
    burst_thumbs: dict[str, list[np.ndarray]] = {}
    for row in reps.itertuples(index=False):
        if row.image_name in thumbs:
            burst_thumbs.setdefault(row.burst_group_id, []).append(thumbs[row.image_name])

    burst_cluster: dict[str, str] = {}
    for (width, height), bursts in burst_res.groupby(["width", "height"]):
        prefix = f"{int(width)}x{int(height)}"
        hashed = [b for b in bursts.index if b in burst_thumbs]
        for b in bursts.index:
            if b not in burst_thumbs:  # no readable frame: own location, never merged
                burst_cluster[b] = f"{prefix}_unk_{b}"
        if hashed:
            hashes = np.stack([background_hash(burst_thumbs[b]) for b in hashed])
            labels = cluster_hashes(hashes, threshold, method=method)
            burst_cluster.update({b: f"{prefix}_c{label:04d}" for b, label in zip(hashed, labels)})

    return df["burst_group_id"].map(burst_cluster)
