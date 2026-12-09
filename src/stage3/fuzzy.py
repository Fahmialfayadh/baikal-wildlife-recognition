"""Zero-Order Sugeno FIS (27 rules) and burst sequence aggregation for Stage 3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.stage2.evaluate import compute_classification_metrics, compute_slice_metrics
from src.stage3.calibration import (
    apply_dual_route_temperatures,
    fit_dual_route_temperatures,
    softmax_np,
)

SPECIES_RARITY_LEVEL: dict[str, int] = {
    "deer": 0,
    "no_animals": 0,
    "bear": 1,
    "boar": 1,
    "hare": 1,
    "badger": 2,
    "lynx": 2,
    "wolf": 2,
}

RARITY_NAMES: tuple[str, ...] = ("Umum", "Menengah", "Langka")


def _left_shoulder(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """1.0 for x <= a, linear drop to 0.0 at x >= b."""
    return np.clip((b - x) / (b - a), 0.0, 1.0)


def _triangle(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Triangular membership peaking at b (1.0) with support [a, c]."""
    left = (x - a) / (b - a)
    right = (c - x) / (c - b)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def _right_shoulder(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """0.0 for x <= a, linear rise to 1.0 at x >= b."""
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def compute_probability_margin(probs: np.ndarray) -> np.ndarray:
    """Compute top-1 minus top-2 calibrated probability margin ``p_(1) - p_(2)``."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError(f"probs must be 2D with >=2 classes, got shape {p.shape}")
    part = np.partition(p, -2, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    return np.clip(top1 - top2, 0.0, 1.0)


@dataclass
class ROIQualityNormalizer:
    """Train-fitted normalizer converting raw Stage 1 & image metrics into ``u2 in [0, 100]``."""

    sharpness_p05: float
    sharpness_p95: float
    contrast_p05: float
    contrast_p95: float

    @classmethod
    def fit(
        cls,
        laplacian_sharpness: np.ndarray | Sequence[float],
        local_contrast: np.ndarray | Sequence[float],
    ) -> "ROIQualityNormalizer":
        sharp = np.log1p(np.maximum(np.asarray(laplacian_sharpness, dtype=np.float64), 0.0))
        contrast = np.maximum(np.asarray(local_contrast, dtype=np.float64), 0.0)
        s05, s95 = np.percentile(sharp, [5.0, 95.0])
        c05, c95 = np.percentile(contrast, [5.0, 95.0])
        if s95 <= s05:
            s95 = s05 + 1.0
        if c95 <= c05:
            c95 = c05 + 1.0
        return cls(
            sharpness_p05=float(s05),
            sharpness_p95=float(s95),
            contrast_p05=float(c05),
            contrast_p95=float(c95),
        )

    def transform(
        self,
        *,
        det_conf_effective: np.ndarray | Sequence[float],
        bbox_area_ratio: np.ndarray | Sequence[float],
        is_ir_grayscale: np.ndarray | Sequence[bool],
        laplacian_sharpness: np.ndarray | Sequence[float],
        local_contrast: np.ndarray | Sequence[float],
    ) -> np.ndarray:
        """Compute composite ROI visual reliability score ``u2 in [0, 100]``."""
        det_conf = np.clip(np.asarray(det_conf_effective, dtype=np.float64), 0.0, 1.0)
        area = np.asarray(bbox_area_ratio, dtype=np.float64)
        is_ir = np.asarray(is_ir_grayscale, dtype=bool)
        sharp_log = np.log1p(np.maximum(np.asarray(laplacian_sharpness, dtype=np.float64), 0.0))
        contrast = np.maximum(np.asarray(local_contrast, dtype=np.float64), 0.0)

        sharp_norm = np.clip(
            (sharp_log - self.sharpness_p05) / (self.sharpness_p95 - self.sharpness_p05),
            0.0,
            1.0,
        )
        contrast_norm = np.clip(
            (contrast - self.contrast_p05) / (self.contrast_p95 - self.contrast_p05),
            0.0,
            1.0,
        )
        # Bbox area saturates smoothly around 15% of frame; Path B (area == 0) gets 0.0.
        area_norm = np.clip(np.sqrt(np.maximum(area, 0.0) / 0.15), 0.0, 1.0)
        color_score = np.where(is_ir, 0.65, 1.0)

        composite = (
            0.35 * det_conf
            + 0.15 * area_norm
            + 0.25 * sharp_norm
            + 0.15 * contrast_norm
            + 0.10 * color_score
        )
        return np.clip(composite * 100.0, 0.0, 100.0)


class SugenoFISEngine:
    """27-rule Zero-Order Sugeno Fuzzy Inference System (docs/architecture_plan v2.md §2.5)."""

    def __init__(self) -> None:
        rules: list[tuple[int, int, int, float, float]] = []
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    c_ijk = float(np.clip(15 + 32 * (2 - i) + 12 * (2 - j) + 14 * k, 10, 95))
                    w_ij = float(0.04 + 0.30 * i + 0.18 * j)
                    rules.append((i, j, k, c_ijk, w_ij))
        self.rules = tuple(rules)
        self._c = np.array([r[3] for r in rules], dtype=np.float64)
        self._w = np.array([r[4] for r in rules], dtype=np.float64)

    @staticmethod
    def _fuzzify_u1(margin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = np.clip(np.asarray(margin, dtype=np.float64), 0.0, 1.0)
        return (
            _left_shoulder(m, 0.40, 0.65),
            _triangle(m, 0.45, 0.65, 0.85),
            _right_shoulder(m, 0.70, 0.90),
        )

    @staticmethod
    def _fuzzify_u2(quality: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.clip(np.asarray(quality, dtype=np.float64), 0.0, 100.0)
        return (
            _left_shoulder(q, 30.0, 55.0),
            _triangle(q, 35.0, 55.0, 75.0),
            _right_shoulder(q, 60.0, 85.0),
        )

    @staticmethod
    def _fuzzify_u3(rarity: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.rint(np.asarray(rarity, dtype=np.float64)).astype(np.int64)
        return (
            (r == 0).astype(np.float64),
            (r == 1).astype(np.float64),
            (r == 2).astype(np.float64),
        )

    @staticmethod
    def classify_triage_zone(scores: np.ndarray | Sequence[float]) -> list[str]:
        """Map triage score to Auto-Accept (<=35), Standard Review (35..70], Critical (>70)."""
        arr = np.asarray(scores, dtype=np.float64).ravel()
        zones: list[str] = []
        for val in arr:
            if val <= 35.0:
                zones.append("Auto-Accept")
            elif val <= 70.0:
                zones.append("Standard Review")
            else:
                zones.append("Critical Expert Review")
        return zones

    def evaluate_batch(
        self,
        margins: np.ndarray | Sequence[float],
        qualities: np.ndarray | Sequence[float],
        rarities: np.ndarray | Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Evaluate ``(w_frame, s_triage, triage_zone)`` across a batch of frames."""
        u1 = np.asarray(margins, dtype=np.float64).ravel()
        u2 = np.asarray(qualities, dtype=np.float64).ravel()
        u3 = np.asarray(rarities, dtype=np.int64).ravel()
        if not (u1.shape == u2.shape == u3.shape):
            raise ValueError(f"Input length mismatch: {u1.shape}, {u2.shape}, {u3.shape}")

        mu1 = self._fuzzify_u1(u1)
        mu2 = self._fuzzify_u2(u2)
        mu3 = self._fuzzify_u3(u3)

        n = u1.shape[0]
        alphas = np.empty((n, 27), dtype=np.float64)
        for r_idx, (i, j, k, _, _) in enumerate(self.rules):
            alphas[:, r_idx] = np.minimum(np.minimum(mu1[i], mu2[j]), mu3[k])

        alpha_sum = alphas.sum(axis=1)
        safe_sum = np.where(alpha_sum > 0.0, alpha_sum, 1.0)
        weights = np.where(alpha_sum > 0.0, (alphas @ self._w) / safe_sum, 0.5)
        triage = np.where(alpha_sum > 0.0, (alphas @ self._c) / safe_sum, 50.0)
        zones = self.classify_triage_zone(triage)
        return weights, triage, zones

    def evaluate(
        self,
        margin: float,
        quality: float,
        rarity: int,
    ) -> tuple[float, float]:
        """Single-frame convenience wrapper matching the §3 inference contract."""
        w, s, _ = self.evaluate_batch([margin], [quality], [rarity])
        return float(w[0]), float(s[0])


def aggregate_burst_logits(
    logits: np.ndarray,
    burst_group_ids: Sequence[Any] | np.ndarray,
    weights: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Aggregate frame logits per ``burst_group_id`` via weighted average.

    Returns:
        frame_seq_logits: Shape ``(N, C)`` where each frame receives its burst's aggregated
            logit vector (enabling direct frame-level comparison against single-frame models).
        burst_summary: Dict with unique burst IDs, burst aggregated logits ``(B, C)``,
            and first-occurrence indices.
    """
    z = np.asarray(logits, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).ravel()
    bursts = np.asarray(burst_group_ids).ravel()
    if z.ndim != 2 or z.shape[0] != w.shape[0] or z.shape[0] != bursts.shape[0]:
        raise ValueError(
            f"Shape mismatch: logits {z.shape}, weights {w.shape}, bursts {bursts.shape}"
        )

    unique_bursts, first_idx, inverse = np.unique(
        bursts, return_index=True, return_inverse=True
    )
    order = np.argsort(first_idx)
    inv_remap = np.empty_like(order)
    inv_remap[order] = np.arange(len(order))
    ordered_inverse = inv_remap[inverse]
    ordered_bursts = unique_bursts[order]
    ordered_first = first_idx[order]

    n_bursts = len(ordered_bursts)
    n_classes = z.shape[1]
    weighted_z = z * w[:, None]

    sum_wz = np.zeros((n_bursts, n_classes), dtype=np.float64)
    sum_w = np.zeros(n_bursts, dtype=np.float64)
    np.add.at(sum_wz, ordered_inverse, weighted_z)
    np.add.at(sum_w, ordered_inverse, w)

    # Guard against all-zero weights in a burst by falling back to uniform mean.
    zero_mask = sum_w <= 0.0
    if zero_mask.any():
        uniform_sum = np.zeros((n_bursts, n_classes), dtype=np.float64)
        counts = np.bincount(ordered_inverse, minlength=n_bursts).astype(np.float64)
        np.add.at(uniform_sum, ordered_inverse, z)
        sum_wz[zero_mask] = uniform_sum[zero_mask]
        sum_w[zero_mask] = np.maximum(counts[zero_mask], 1.0)

    burst_logits = sum_wz / sum_w[:, None]
    frame_seq_logits = burst_logits[ordered_inverse]

    return frame_seq_logits, {
        "burst_ids": ordered_bursts,
        "burst_logits": burst_logits,
        "first_indices": ordered_first,
        "inverse": ordered_inverse,
    }


def _extract_logits_and_arrays(df: Any, classes: Sequence[str]) -> dict[str, Any]:
    logit_cols = [f"logit_{i}" for i in range(len(classes))]
    return {
        "logits": df[logit_cols].to_numpy(dtype=np.float64),
        "y_true": df["class_idx"].to_numpy(dtype=np.int64),
        "is_path_a": df["is_path_a"].to_numpy(dtype=bool),
        "is_ir": df["is_ir_grayscale"].to_numpy(dtype=bool),
        "det_conf_eff": df["det_conf_effective"].to_numpy(dtype=np.float64),
        "bbox_area": df["bbox_area_ratio"].to_numpy(dtype=np.float64),
        "sharpness": df["laplacian_sharpness"].to_numpy(dtype=np.float64),
        "contrast": df["local_contrast"].to_numpy(dtype=np.float64),
        "burst_id": df["burst_group_id"].to_numpy(),
    }


def run_stage3_ablation(
    val_df: Any,
    test_df: Any,
    train_index_df: Any,
    classes: Sequence[str],
    *,
    temp_bounds: tuple[float, float] = (0.1, 10.0),
    ece_bins: int = 15,
) -> dict[str, Any]:
    """Run Stage 3 Temperature Scaling and M3a (baseline) vs M3b (Sugeno FIS) ablation."""
    val_arr = _extract_logits_and_arrays(val_df, classes)
    test_arr = _extract_logits_and_arrays(test_df, classes)

    calibration = fit_dual_route_temperatures(
        val_arr["logits"],
        val_arr["y_true"],
        val_arr["is_path_a"],
        bounds=temp_bounds,
        ece_bins=ece_bins,
    )

    roi_norm = ROIQualityNormalizer.fit(
        train_index_df["laplacian_sharpness"].to_numpy(dtype=np.float64),
        train_index_df["local_contrast"].to_numpy(dtype=np.float64),
    )
    fis = SugenoFISEngine()
    class_rarities = np.array([SPECIES_RARITY_LEVEL[str(c)] for c in classes], dtype=np.int64)

    split_inputs = {"val": (val_df, val_arr), "test": (test_df, test_arr)}
    ablation_results: dict[str, Any] = {
        "calibration": calibration.to_dict(),
        "roi_normalizer": {
            "sharpness_p05": roi_norm.sharpness_p05,
            "sharpness_p95": roi_norm.sharpness_p95,
            "contrast_p05": roi_norm.contrast_p05,
            "contrast_p95": roi_norm.contrast_p95,
        },
        "splits": {},
    }

    for split_name, (split_df, arr) in split_inputs.items():
        z_cal = apply_dual_route_temperatures(
            arr["logits"], arr["is_path_a"], calibration.temp_a, calibration.temp_b
        )
        p_cal = softmax_np(z_cal)
        margins = compute_probability_margin(p_cal)
        pred_cal = np.argmax(p_cal, axis=1)
        rarities = class_rarities[pred_cal]
        roi_qual = roi_norm.transform(
            det_conf_effective=arr["det_conf_eff"],
            bbox_area_ratio=arr["bbox_area"],
            is_ir_grayscale=arr["is_ir"],
            laplacian_sharpness=arr["sharpness"],
            local_contrast=arr["contrast"],
        )

        w_uniform = np.ones(len(split_df), dtype=np.float64)
        w_conf = np.max(p_cal, axis=1)
        w_fis, triage_scores, triage_zones = fis.evaluate_batch(margins, roi_qual, rarities)

        modes = {
            "single_frame_cal": (z_cal, None),
            "M3a_uniform": aggregate_burst_logits(z_cal, arr["burst_id"], w_uniform),
            "M3a_conf": aggregate_burst_logits(z_cal, arr["burst_id"], w_conf),
            "M3b_sugeno_fis": aggregate_burst_logits(z_cal, arr["burst_id"], w_fis),
        }

        split_out: dict[str, Any] = {
            "roi_quality": roi_qual,
            "margins": margins,
            "fis_weights": w_fis,
            "triage_scores": triage_scores,
            "triage_zones": triage_zones,
            "triage_zone_counts": {
                zone: triage_zones.count(zone)
                for zone in ("Auto-Accept", "Standard Review", "Critical Expert Review")
            },
            "modes": {},
        }

        for mode_name, (seq_logits, burst_info) in modes.items():
            probs_seq = softmax_np(seq_logits)
            preds_seq = np.argmax(probs_seq, axis=1)
            frame_metrics = compute_classification_metrics(
                arr["y_true"], preds_seq, classes, probs=probs_seq
            )
            frame_slices = compute_slice_metrics(
                arr["y_true"],
                preds_seq,
                classes,
                is_path_a=arr["is_path_a"],
                is_ir_grayscale=arr["is_ir"],
            )

            mode_entry: dict[str, Any] = {
                "frame_logits": seq_logits,
                "frame_probs": probs_seq,
                "frame_preds": preds_seq,
                "frame_metrics": frame_metrics,
                "frame_slices": frame_slices,
            }
            if burst_info is not None:
                first_idx = burst_info["first_indices"]
                b_logits = burst_info["burst_logits"]
                b_probs = softmax_np(b_logits)
                b_preds = np.argmax(b_probs, axis=1)
                b_true = arr["y_true"][first_idx]
                mode_entry["burst_metrics"] = compute_classification_metrics(
                    b_true, b_preds, classes, probs=b_probs
                )
                mode_entry["burst_preds"] = b_preds
                mode_entry["burst_true"] = b_true
            split_out["modes"][mode_name] = mode_entry

        ablation_results["splits"][split_name] = split_out

    return ablation_results
