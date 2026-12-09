"""Stage 3: Dual-route temperature scaling, Sugeno FIS, and burst sequence aggregation."""

from src.stage3.calibration import (
    DualRouteCalibration,
    apply_dual_route_temperatures,
    expected_calibration_error,
    fit_dual_route_temperatures,
    fit_temperature,
    nll_loss_np,
    softmax_np,
)
from src.stage3.fuzzy import (
    RARITY_NAMES,
    SPECIES_RARITY_LEVEL,
    ROIQualityNormalizer,
    SugenoFISEngine,
    aggregate_burst_logits,
    run_stage3_ablation,
)

__all__ = [
    "DualRouteCalibration",
    "RARITY_NAMES",
    "ROIQualityNormalizer",
    "SPECIES_RARITY_LEVEL",
    "SugenoFISEngine",
    "aggregate_burst_logits",
    "apply_dual_route_temperatures",
    "expected_calibration_error",
    "fit_dual_route_temperatures",
    "fit_temperature",
    "nll_loss_np",
    "run_stage3_ablation",
    "softmax_np",
]
