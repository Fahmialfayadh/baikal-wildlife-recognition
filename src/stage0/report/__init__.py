"""Stage 0 audit summaries, diagnostics, and DoD checks.

The public names are re-exported here so existing imports such as
``from src.stage0.report import verify_manifest_dod`` keep working.
"""

from ..manifest.rules import low_conf_rescue_train_mask
from .checks import check_leakage, verify_manifest_dod
from .diagnostics import build_cluster_diagnostics
from .summary import build_split_summary, format_waterfall_report

__all__ = [
    "build_cluster_diagnostics",
    "build_split_summary",
    "check_leakage",
    "format_waterfall_report",
    "low_conf_rescue_train_mask",
    "verify_manifest_dod",
]
