"""Unit tests validating the standalone Stage 2 modeling notebook and embedded evaluation logic."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "script" / "stage2" / "stage2_modeling.ipynb"
CLASSES = ("badger", "bear", "boar", "deer", "hare", "lynx", "no_animals", "wolf")


def _load_notebook() -> dict[str, Any]:
    assert NOTEBOOK_PATH.is_file(), f"Notebook missing: {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _load_embedded_eval_namespace() -> dict[str, Any]:
    nb = _load_notebook()
    target_src = None
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if "def compute_confusion_matrix(" in src and "def save_evaluation_bundle(" in src:
                target_src = src
                break
    assert target_src is not None, "Embedded evaluation cell not found in notebook"
    ns: dict[str, Any] = {}
    exec(compile(target_src, str(NOTEBOOK_PATH), "exec"), ns)
    return ns


def test_notebook_is_standalone_valid_and_alternating() -> None:
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    lowered = raw.lower()
    assert "stage3" not in lowered
    assert "sugeno" not in lowered
    assert "fuzzy" not in lowered

    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) >= 12
    assert cells[-1]["cell_type"] == "markdown"

    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            code_src = "".join(cell["source"])
            code_lower = code_src.lower()
            assert "from src" not in code_lower
            assert "import src" not in code_lower
            assert "git clone" not in code_lower
            cleaned = "\n".join(
                line for line in code_src.splitlines() if not line.lstrip().startswith(("!", "%"))
            )
            ast.parse(cleaned)
            assert idx + 1 < len(cells) and cells[idx + 1]["cell_type"] == "markdown", (
                f"Code cell {idx} must be followed by a markdown analysis cell"
            )


def test_notebook_inline_config_matches_preprocess_classes_and_epochs() -> None:
    prep_cfg = yaml.safe_load((REPO_ROOT / "configs" / "preprocess_v1.yaml").read_text("utf-8"))
    nb = _load_notebook()

    cfg_src = None
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if "M2A_CFG =" in src and "M2B_CFG =" in src:
                cfg_src = src
                break
    assert cfg_src is not None

    tree = ast.parse(cfg_src)
    literals: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"CLASSES", "M1_CFG", "M2A_CFG", "M2B_CFG"}:
                literals[name] = ast.literal_eval(node.value)

    assert list(literals["CLASSES"]) == list(prep_cfg["classes"])
    assert literals["M2A_CFG"]["epochs"] == 12
    assert literals["M2A_CFG"]["patience"] == 4
    assert literals["M2B_CFG"]["epochs"] == 10
    assert literals["M2B_CFG"]["patience"] == 4
    assert literals["M1_CFG"]["early_stopping_rounds"] == 30


def test_embedded_priors_and_sample_weights() -> None:
    ns = _load_embedded_eval_namespace()
    labels = np.array([0, 0, 1, 1, 1, 1, 2], dtype=np.int64)
    priors = ns["compute_class_priors"](labels, num_classes=4, eps=1e-12)
    assert priors.shape == (4,)
    assert np.isclose(priors.sum(), 1.0)
    assert priors[1] > priors[0] > priors[2] > priors[3]

    weights = ns["compute_class_sample_weights"](labels, num_classes=4, power=0.5)
    assert weights.shape == labels.shape
    assert float(weights.mean()) == pytest.approx(1.0, rel=1e-5)
    assert weights[6] > weights[0] > weights[2]


def test_embedded_confusion_matrix_metrics_and_bundles(tmp_path: Path) -> None:
    ns = _load_embedded_eval_namespace()

    y_true = np.array([0, 0, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 0], dtype=np.int64)
    cm = ns["compute_confusion_matrix"](y_true, y_pred, num_classes=4)
    cm_row = ns["normalize_confusion_matrix"](cm, mode="true")
    assert np.all(np.isfinite(cm_row))
    assert cm_row[0, 0] == pytest.approx(0.5)
    assert cm_row[3].sum() == pytest.approx(0.0)

    yt_full = np.array([0, 1, 2, 3, 4, 5, 6, 7, 3, 6], dtype=np.int64)
    yp_full = np.array([0, 1, 2, 3, 6, 5, 6, 0, 3, 6], dtype=np.int64)
    is_path_a = np.array([True, True, True, True, False, False, True, True, True, False])
    is_ir = np.array([False, False, True, False, True, True, False, True, False, True])

    metrics = ns["save_evaluation_bundle"](
        tmp_path,
        "M2a_val",
        yt_full,
        yp_full,
        CLASSES,
        is_path_a=is_path_a,
        is_ir_grayscale=is_ir,
    )
    assert 0.0 < metrics["macro_f1"] < 1.0
    assert (tmp_path / "M2a_val_metrics.json").is_file()
    assert (tmp_path / "M2a_val_per_class.csv").is_file()
    assert (tmp_path / "M2a_val_cm_counts.csv").is_file()
    assert (tmp_path / "M2a_val_cm_normalized.csv").is_file()
    assert (tmp_path / "M2a_val_confusion_matrix.png").stat().st_size > 1000

    with open(tmp_path / "M2a_val_cm_counts.csv", encoding="utf-8") as fh:
        assert len(list(csv.reader(fh))) == 9

    cm_arr = np.array(metrics["confusion_matrix_counts"], dtype=np.int64)
    comp_path = tmp_path / "comparison.png"
    fig = ns["plot_confusion_matrix_comparison"](
        {"M1": cm_arr, "M2a": cm_arr},
        CLASSES,
        title="Comparison Test",
        metrics_map={"M1": metrics, "M2a": metrics},
        save_path=comp_path,
    )
    plt.close(fig)
    assert comp_path.is_file() and comp_path.stat().st_size > 1000
