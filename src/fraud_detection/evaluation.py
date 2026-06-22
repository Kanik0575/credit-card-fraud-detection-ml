from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    beta: float = 2.0,
    minimum_precision: float = 0.80,
) -> tuple[float, dict[str, float]]:
    """Choose a threshold on validation data only, favoring recall under a precision floor."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    eligible = np.flatnonzero(precision >= minimum_precision)
    if eligible.size:
        index = eligible[np.argmax(recall[eligible])]
        rule = "maximum_recall_at_precision_floor"
    else:
        beta_squared = beta**2
        fbeta = (1 + beta_squared) * precision * recall / (
            beta_squared * precision + recall + np.finfo(float).eps
        )
        index = int(np.nanargmax(fbeta))
        rule = f"maximum_f{beta:g}_fallback"
    return float(thresholds[index]), {
        "selection_precision": float(precision[index]),
        "selection_recall": float(recall[index]),
        "selection_rule": rule,
    }


def classification_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float | int | list[list[int]]]:
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions)
    return {
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "threshold": float(threshold),
        "true_negatives": int(matrix[0, 0]),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
        "confusion_matrix": matrix.tolist(),
    }


def save_precision_recall_plot(y_true: np.ndarray, scores: np.ndarray, path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    prevalence = float(np.mean(y_true))
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(recall, precision, color="#dc2626", linewidth=2, label="Selected model")
    axis.axhline(prevalence, color="#64748b", linestyle="--", label=f"Baseline ({prevalence:.4f})")
    axis.set(xlabel="Recall", ylabel="Precision", title="Test-set precision–recall curve")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_json(value: dict, path: Path) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")

