"""Domain rules shared by pruning, reporting, and orchestration."""

from __future__ import annotations

import pandas as pd

from .constants import RESCUE_MIN_CONF, RESCUE_SOURCE, ROUTE_FLOOR


def low_conf_rescue_train_mask(manifest_df: pd.DataFrame) -> pd.Series:
    """Flag train animal rows rescued by MDV6 below the training confidence floor."""
    is_train = manifest_df["split"] == "train"
    is_animal = manifest_df["class"] != "no_animals"
    is_mdv6 = manifest_df["detector_source"] == RESCUE_SOURCE
    conf = manifest_df["max_animal_conf"]
    in_low_band = (conf >= ROUTE_FLOOR) & (conf < RESCUE_MIN_CONF)

    return is_train & is_animal & is_mdv6 & in_low_band
