"""Stage 3: Sequence Aggregation using Simple Average (Uniform Weighting).
Supports aggregating logits/probabilities from both Deep Learning (DL) models 
(with route-specific temperature scaling) and XGBoost models across burst groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def apply_temperature_scaling(logits: torch.Tensor | np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Apply temperature scaling to raw logits."""
    if isinstance(logits, torch.Tensor):
        logits_np = logits.detach().cpu().numpy()
    else:
        logits_np = np.asarray(logits, dtype=np.float32)
    
    if temperature <= 0:
        raise ValueError("Temperature must be greater than 0.")
    
    scaled = logits_np / temperature
    # Compute softmax probabilities
    exp_logits = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    return probs


class SimpleSequenceAggregator:
    """Aggregates frame-level predictions (DL logits or XGBoost probs) 
    within each burst group using simple average pooling (uniform weighting).
    """

    def __init__(self, temperature_a: float = 1.0, temperature_b: float = 1.0, num_classes: int = 8):
        self.temp_a = temperature_a
        self.temp_b = temperature_b
        self.num_classes = num_classes

    def aggregate_burst(
        self,
        frame_preds: list[dict],
    ) -> dict:
        """Aggregate predictions of all frames belonging to a single burst group.

        Args:
            frame_preds: List of dictionaries, each containing:
                - 'scores': np.ndarray or torch.Tensor (logits for DL or probs for XGBoost)
                - 'route': str ('Path_A' or 'Path_B') - used if inputs are DL logits
                - 'is_dl': bool (True if logits, False if probabilities like XGBoost)

        Returns:
            dict with aggregated probabilities, predicted class index, and confidence.
        """
        if not frame_preds:
            raise ValueError("frame_preds list cannot be empty for a burst group.")

        processed_probs = []

        for frame in frame_preds:
            scores = frame["scores"]
            is_dl = frame.get("is_dl", True)

            if is_dl:
                route = frame.get("route", "Path_A")
                temp = self.temp_a if route == "Path_A" else self.temp_b
                probs = apply_temperature_scaling(scores, temperature=temp)
            else:
                # XGBoost already outputs probabilities (softprob)
                if isinstance(scores, torch.Tensor):
                    probs = scores.detach().cpu().numpy()
                else:
                    probs = np.asarray(scores, dtype=np.float32)
            
            processed_probs.append(probs)

        # Simple average pooling across all frames in the burst group
        stacked_probs = np.stack(processed_probs, axis=0)
        mean_probs = np.mean(stacked_probs, axis=0)

        pred_class_idx = int(np.argmax(mean_probs))
        confidence = float(mean_probs[pred_class_idx])

        return {
            "aggregated_probs": mean_probs,
            "pred_class_idx": pred_class_idx,
            "confidence": confidence,
            "frame_count": len(frame_preds),
        }

    def aggregate_dataset(self, df_frames: pd.DataFrame, group_col: str = "burst_group_id") -> pd.DataFrame:
        """Batch aggregate a dataframe containing frame-level predictions grouped by burst."""
        results = []
        for burst_id, group in df_frames.groupby(group_col):
            frame_preds = []
            for _, row in group.iterrows():
                frame_preds.append({
                    "scores": row["scores"],
                    "route": row.get("route", "Path_A"),
                    "is_dl": row.get("is_dl", True),
                })
            
            agg = self.aggregate_burst(frame_preds)
            results.append({
                group_col: burst_id,
                "pred_class_idx": agg["pred_class_idx"],
                "confidence": agg["confidence"],
                "frame_count": agg["frame_count"],
                "aggregated_probs": agg["aggregated_probs"].tolist(),
            })

        return pd.DataFrame(results)