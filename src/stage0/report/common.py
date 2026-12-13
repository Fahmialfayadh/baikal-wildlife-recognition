"""Small shared helpers for Stage 0 reports."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def count_by_class(series: pd.Series, classes: Sequence[str]) -> pd.Series:
    """Count values and keep every requested class, including missing ones."""
    counts = series.value_counts()
    return counts.reindex(classes, fill_value=0)
