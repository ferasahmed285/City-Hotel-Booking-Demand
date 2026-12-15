import pytest

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from src.evaluation.metrics import classification_metrics


def test_shared_classification_metrics_match_sklearn():
    # Same inputs for both implementations
    y_true = [0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    y_pred = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0]
    y_score = [0.1, 0.9, 0.7, 0.8, 0.4, 0.2, 0.85, 0.15, 0.3, 0.25]

    # Your shared evaluation function
    shared = classification_metrics(y_true, y_pred, y_score)

    # Classification member's direct Scikit-learn calculations
    direct = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(y_true, y_score),
    }

    # Compare all shared metrics with the direct calculations
    assert shared["accuracy"] == pytest.approx(direct["accuracy"])
    assert shared["precision"] == pytest.approx(direct["precision"])
    assert shared["recall"] == pytest.approx(direct["recall"])
    assert shared["f1"] == pytest.approx(direct["f1"])

    assert shared["confusion_matrix"] == direct["confusion_matrix"]

    assert shared["roc_auc"] == pytest.approx(direct["roc_auc"])

    # Shared code calls this pr_auc; classification calls it average_precision
    assert shared["pr_auc"] == pytest.approx(direct["average_precision"])
