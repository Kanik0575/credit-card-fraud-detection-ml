import numpy as np

from fraud_detection.evaluation import classification_metrics, select_threshold


def test_threshold_respects_precision_floor_when_possible():
    y_true = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.05, 0.10, 0.80, 0.85, 0.95])
    threshold, details = select_threshold(y_true, scores, minimum_precision=0.60)
    assert threshold == 0.80
    assert details["selection_precision"] >= 0.60
    assert details["selection_recall"] == 1.0


def test_metrics_use_explicit_threshold():
    metrics = classification_metrics(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.7, 0.6, 0.9]), threshold=0.65
    )
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
