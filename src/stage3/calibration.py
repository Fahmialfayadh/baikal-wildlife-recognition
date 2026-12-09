"""Dual-route Temperature Scaling (T_A for Path A, T_B for Path B) and calibration metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"logits must be 2D, got shape {z.shape}")
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def nll_loss_np(logits: np.ndarray, y_true: np.ndarray | Sequence[int]) -> float:
    """Mean cross-entropy / negative log-likelihood in NumPy."""
    z = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    if z.ndim != 2 or z.shape[0] != yt.shape[0]:
        raise ValueError(f"Shape mismatch: logits {z.shape} vs y_true {yt.shape}")
    if yt.size == 0:
        return 0.0
    shifted = z - np.max(z, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(yt.shape[0]), yt]))


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence[int],
    *,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) across confidence bins."""
    p = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    if p.ndim != 2 or p.shape[0] != yt.shape[0]:
        raise ValueError(f"Shape mismatch: probs {p.shape} vs y_true {yt.shape}")
    if yt.size == 0:
        return 0.0

    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == yt).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(yt.size)
    for b in range(int(n_bins)):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        bin_acc = float(accuracies[mask].mean())
        bin_conf = float(confidences[mask].mean())
        ece += (cnt / n) * abs(bin_acc - bin_conf)
    return float(ece)


def fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray | Sequence[int],
    *,
    bounds: tuple[float, float] = (0.1, 10.0),
) -> float:
    """Optimize scalar temperature ``T > 0`` minimizing validation NLL."""
    z = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    if yt.size == 0:
        return 1.0

    result = minimize_scalar(
        lambda t: nll_loss_np(z / float(t), yt),
        bounds=(float(bounds[0]), float(bounds[1])),
        method="bounded",
    )
    return float(result.x)


@dataclass(frozen=True)
class DualRouteCalibration:
    temp_a: float
    temp_b: float
    n_path_a: int
    n_path_b: int
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    nll_a_before: float
    nll_a_after: float
    nll_b_before: float
    nll_b_after: float
    ece_a_before: float
    ece_a_after: float
    ece_b_before: float
    ece_b_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "temp_a": self.temp_a,
            "temp_b": self.temp_b,
            "n_path_a": self.n_path_a,
            "n_path_b": self.n_path_b,
            "nll_before": self.nll_before,
            "nll_after": self.nll_after,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "nll_a_before": self.nll_a_before,
            "nll_a_after": self.nll_a_after,
            "nll_b_before": self.nll_b_before,
            "nll_b_after": self.nll_b_after,
            "ece_a_before": self.ece_a_before,
            "ece_a_after": self.ece_a_after,
            "ece_b_before": self.ece_b_before,
            "ece_b_after": self.ece_b_after,
        }


def apply_dual_route_temperatures(
    logits: np.ndarray,
    is_path_a: np.ndarray | Sequence[bool],
    temp_a: float,
    temp_b: float,
) -> np.ndarray:
    """Scale logits independently by ``temp_a`` (Path A) and ``temp_b`` (Path B)."""
    z = np.asarray(logits, dtype=np.float64)
    mask_a = np.asarray(is_path_a, dtype=bool).ravel()
    if z.ndim != 2 or z.shape[0] != mask_a.shape[0]:
        raise ValueError(f"Shape mismatch: logits {z.shape} vs is_path_a {mask_a.shape}")
    temps = np.where(mask_a, float(temp_a), float(temp_b)).reshape(-1, 1)
    return z / temps


def fit_dual_route_temperatures(
    val_logits: np.ndarray,
    val_y: np.ndarray | Sequence[int],
    val_is_path_a: np.ndarray | Sequence[bool],
    *,
    bounds: tuple[float, float] = (0.1, 10.0),
    ece_bins: int = 15,
) -> DualRouteCalibration:
    """Fit independent temperatures ``T_A`` and ``T_B`` on the validation set."""
    z = np.asarray(val_logits, dtype=np.float64)
    yt = np.asarray(val_y, dtype=np.int64).ravel()
    mask_a = np.asarray(val_is_path_a, dtype=bool).ravel()
    mask_b = ~mask_a

    temp_a = fit_temperature(z[mask_a], yt[mask_a], bounds=bounds) if mask_a.any() else 1.0
    temp_b = fit_temperature(z[mask_b], yt[mask_b], bounds=bounds) if mask_b.any() else 1.0

    z_cal = apply_dual_route_temperatures(z, mask_a, temp_a, temp_b)
    p_before = softmax_np(z)
    p_after = softmax_np(z_cal)

    return DualRouteCalibration(
        temp_a=temp_a,
        temp_b=temp_b,
        n_path_a=int(mask_a.sum()),
        n_path_b=int(mask_b.sum()),
        nll_before=nll_loss_np(z, yt),
        nll_after=nll_loss_np(z_cal, yt),
        ece_before=expected_calibration_error(p_before, yt, n_bins=ece_bins),
        ece_after=expected_calibration_error(p_after, yt, n_bins=ece_bins),
        nll_a_before=nll_loss_np(z[mask_a], yt[mask_a]) if mask_a.any() else 0.0,
        nll_a_after=nll_loss_np(z_cal[mask_a], yt[mask_a]) if mask_a.any() else 0.0,
        nll_b_before=nll_loss_np(z[mask_b], yt[mask_b]) if mask_b.any() else 0.0,
        nll_b_after=nll_loss_np(z_cal[mask_b], yt[mask_b]) if mask_b.any() else 0.0,
        ece_a_before=expected_calibration_error(p_before[mask_a], yt[mask_a], n_bins=ece_bins)
        if mask_a.any()
        else 0.0,
        ece_a_after=expected_calibration_error(p_after[mask_a], yt[mask_a], n_bins=ece_bins)
        if mask_a.any()
        else 0.0,
        ece_b_before=expected_calibration_error(p_before[mask_b], yt[mask_b], n_bins=ece_bins)
        if mask_b.any()
        else 0.0,
        ece_b_after=expected_calibration_error(p_after[mask_b], yt[mask_b], n_bins=ece_bins)
        if mask_b.any()
        else 0.0,
    )
