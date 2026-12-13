"""Camera identity from background pHash.

The public names are re-exported here so existing imports such as
``from src.stage0.cluster import assign_camera_clusters`` keep working.
"""

from .cache import extract_thumbnails
from .clustering import assign_camera_clusters, cluster_hashes
from .representatives import representatives
from .thumbnails import background_hash, masked_thumbnail

__all__ = [
    "assign_camera_clusters",
    "background_hash",
    "cluster_hashes",
    "extract_thumbnails",
    "masked_thumbnail",
    "representatives",
]
