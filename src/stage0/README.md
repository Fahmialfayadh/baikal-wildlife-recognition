# Stage 0

Stage 0 joins Stage 1 detections with tar metadata, assigns camera clusters,
splits data by burst/camera, and applies train-only GDP-CT pruning. The output
is `stage0/manifest_splits.parquet`.

![Detail Mekanisme Pruning Stage 0](../../docs/diagrams/flowchart_pruning.svg)

## Layout

| Path | Responsibility |
| --- | --- |
| `run.py` | Orchestrates Stage 0 and writes the manifest. |
| `cluster/representatives.py` | Picks evenly spaced frames from each burst. |
| `cluster/thumbnails.py` | Masks animal boxes and computes the 64-bit pHash. |
| `cluster/cache.py` | Streams tar members and caches thumbnails per tar. |
| `cluster/clustering.py` | Clusters hashes and assigns `camera_cluster_id`. |
| `manifest/join.py` | Joins inputs and normalizes boxes/confidences. |
| `manifest/split.py` | Chooses whole camera clusters for `val` and bursts for `test`. |
| `manifest/prune.py` | Runs water-filling and GDP-CT train pruning. |
| `manifest/rules.py` | Shared pruning rules such as low-confidence rescue. |
| `manifest/finalize.py` | Adds final columns and checks leakage/coverage. |
| `report/summary.py` | Builds split/pruning tables and text waterfall. |
| `report/diagnostics.py` | Builds per-class camera-cluster diagnostics. |
| `report/checks.py` | Checks leakage and definition-of-done constraints. |

The package `__init__.py` files re-export the old public names, so imports such
as `from src.stage0.cluster import assign_camera_clusters` stay valid.

## Flow

1. `join_inputs()` builds one row per available Stage 1 frame.
2. `representatives()` + `extract_thumbnails()` + `assign_camera_clusters()`
   create `camera_cluster_id` per burst.
3. `finalize()` calls `split_groups()` and `prune_keep()`, then verifies
   leakage and class coverage.
4. `run()` writes the manifest and logs the split/pruning summary.

## Verification

```bash
python3 -m pytest -q tests/test_stage0.py
```
