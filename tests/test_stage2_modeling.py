"""Unit tests for Stage 2 losses, confusion matrix evaluation, config, and modeling notebook."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.stage2.evaluate import (
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_slice_metrics,
    normalize_confusion_matrix,
    plot_confusion_matrix,
    plot_confusion_matrix_comparison,
    save_evaluation_bundle,
)
from src.stage2.losses import (
    apply_logit_adjustment_np,
    compute_class_priors,
    compute_class_sample_weights,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("badger", "bear", "boar", "deer", "hare", "lynx", "no_animals", "wolf")


def test_compute_class_priors_and_sample_weights() -> None:
    labels = np.array([0, 0, 1, 1, 1, 1, 2], dtype=np.int64)
    priors = compute_class_priors(labels, num_classes=4, eps=1e-12)
    assert priors.shape == (4,)
    assert np.isclose(priors.sum(), 1.0)
    assert priors[1] > priors[0] > priors[2] > priors[3]

    weights = compute_class_sample_weights(labels, num_classes=4, power=0.5)
    assert weights.shape == labels.shape
    assert float(weights.mean()) == pytest.approx(1.0, rel=1e-5)
    # Rarest present class (2) gets larger weight than majority class (1)
    assert weights[6] > weights[0] > weights[2]

    with pytest.raises(ValueError):
        compute_class_sample_weights(labels, num_classes=4, power=-0.1)


def test_apply_logit_adjustment_np() -> None:
    logits = np.zeros((2, 3), dtype=np.float64)
    priors = np.array([0.1, 0.3, 0.6], dtype=np.float64)
    adjusted = apply_logit_adjustment_np(logits, priors, tau=1.0)
    assert np.allclose(adjusted[0], np.log(priors))
    assert adjusted.shape == (2, 3)


def test_confusion_matrix_and_zero_support_normalization() -> None:
    y_true = np.array([0, 0, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 0], dtype=np.int64)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=4)
    expected = np.array(
        [
            [1, 1, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert np.array_equal(cm, expected)

    cm_row = normalize_confusion_matrix(cm, mode="true")
    assert np.all(np.isfinite(cm_row))
    assert cm_row[0, 0] == pytest.approx(0.5)
    assert cm_row[0, 1] == pytest.approx(0.5)
    assert cm_row[3].sum() == pytest.approx(0.0)


def test_compute_classification_metrics_and_slices() -> None:
    # Construct deterministic multi-class predictions across all 8 classes
    y_true = np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    y_pred = np.array([0, 7, 1, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    probs = np.full((10, 8), 0.02, dtype=np.float64)
    for i, p in enumerate(y_pred):
        probs[i, p] = 0.86

    metrics = compute_classification_metrics(y_true, y_pred, CLASSES, probs=probs)
    assert metrics["n_samples"] == 10
    assert 0.0 < metrics["macro_f1"] < 1.0
    assert 0.0 < metrics["tail_macro_f1"] < 1.0
    assert metrics["accuracy"] == pytest.approx(0.9)
    assert len(metrics["per_class"]) == 8
    assert metrics["top_confusions"][0]["true_class"] == "badger"
    assert metrics["top_confusions"][0]["pred_class"] == "wolf"
    assert metrics["top_confusions"][0]["count"] == 1
    assert "nll" in metrics

    is_path_a = np.array([True, True, True, True, True, False, False, False, False, False])
    is_ir = np.array([False, True, False, True, False, True, False, True, False, True])
    slices = compute_slice_metrics(y_true, y_pred, CLASSES, is_path_a, is_ir)
    assert set(slices.keys()) == {"Path_A", "Path_B", "RGB", "IR_grayscale"}
    assert slices["Path_A"]["n_samples"] == 5
    assert slices["Path_B"]["n_samples"] == 5


def test_confusion_matrix_plots_and_bundle_outputs(tmp_path: Path) -> None:
    y_true = np.array([0, 1, 2, 3, 4, 5, 6, 7, 3, 6], dtype=np.int64)
    y_pred = np.array([0, 1, 2, 3, 6, 5, 6, 0, 3, 6], dtype=np.int64)
    is_path_a = np.array([True, True, True, True, False, False, True, True, True, False])
    is_ir = np.array([False, False, True, False, True, True, False, True, False, True])

    metrics = save_evaluation_bundle(
        tmp_path,
        "M2a_val",
        y_true,
        y_pred,
        CLASSES,
        is_path_a=is_path_a,
        is_ir_grayscale=is_ir,
    )
    assert (tmp_path / "M2a_val_metrics.json").is_file()
    assert (tmp_path / "M2a_val_per_class.csv").is_file()
    assert (tmp_path / "M2a_val_cm_counts.csv").is_file()
    assert (tmp_path / "M2a_val_cm_normalized.csv").is_file()
    assert (tmp_path / "M2a_val_confusion_matrix.png").stat().st_size > 1000

    with open(tmp_path / "M2a_val_cm_counts.csv", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 9  # header + 8 classes

    cm = np.array(metrics["confusion_matrix_counts"], dtype=np.int64)
    comp_path = tmp_path / "comparison.png"
    fig = plot_confusion_matrix_comparison(
        {"M1": cm, "M2a": cm},
        CLASSES,
        title="Comparison Test",
        metrics_map={"M1": metrics, "M2a": metrics},
        save_path=comp_path,
    )
    plt.close(fig)
    assert comp_path.is_file() and comp_path.stat().st_size > 1000


def test_stage2_config_matches_preprocess_classes() -> None:
    prep_cfg = yaml.safe_load((REPO_ROOT / "configs" / "preprocess_v1.yaml").read_text("utf-8"))
    s2_cfg = yaml.safe_load((REPO_ROOT / "configs" / "stage2_v1.yaml").read_text("utf-8"))
    assert s2_cfg["classes"] == prep_cfg["classes"]
    assert tuple(s2_cfg["classes"]) == CLASSES
    assert "stage3" not in s2_cfg


def test_stage2_modeling_notebook_structure_and_ast() -> None:
    nb_path = REPO_ROOT / "script" / "stage2" / "stage2_modeling.ipynb"
    assert nb_path.is_file()
    raw_nb = nb_path.read_text(encoding="utf-8")
    lowered = raw_nb.lower()
    assert "stage3" not in lowered
    assert "sugeno" not in lowered
    assert "fuzzy" not in lowered

    nb = json.loads(raw_nb)
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) >= 12
    assert cells[-1]["cell_type"] == "markdown"

    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            source_lines = "".join(cell["source"]).splitlines()
            cleaned = "\n".join(
                line for line in source_lines if not line.lstrip().startswith(("!", "%"))
            )
            ast.parse(cleaned)
            assert idx + 1 < len(cells) and cells[idx + 1]["cell_type"] == "markdown", (
                f"Code cell {idx} must be followed by a markdown analysis cell"
            )
