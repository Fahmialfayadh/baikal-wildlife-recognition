"""Select representative frames from each burst."""

from __future__ import annotations

import pandas as pd


def representatives(df: pd.DataFrame, per_group: int = 3) -> pd.DataFrame:
    """Select up to ``per_group`` evenly spaced frames from each burst."""
    representative_frames: list[pd.DataFrame] = []

    sorted_frames = df.sort_values("seq_idx")
    bursts = sorted_frames.groupby("burst_group_id", sort=True)

    for _, burst in bursts:
        frame_count = len(burst)
        step = (frame_count - 1) / max(per_group - 1, 1)

        positions: list[int] = []
        for index in range(per_group):
            position = round(index * step)
            if position not in positions:
                positions.append(position)

        selected_frames = burst.iloc[positions[:per_group]]
        representative_frames.append(selected_frames)

    if not representative_frames:
        return df.iloc[0:0]

    return pd.concat(representative_frames, ignore_index=True)
