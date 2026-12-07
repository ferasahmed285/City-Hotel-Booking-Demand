
import numpy as np
import pytest

from src.evaluation.metrics import (
    regression_metrics,
    classification_metrics,
    clustering_metrics,
)


def test_regression_metrics():
    # Arrange: prepare actual and predicted values
    y_true = [100, 150, 200, 120, 180]
    y_pred = [110, 140, 180, 130, 190]

    # Act: calculate metrics
    results = regression_metrics(y_true, y_pred)

    # Assert: check that the results are correct
    assert results["MAE"] == pytest.approx(12.0)
    assert results["MSE"] == pytest.approx(160.0)
    assert results["RMSE"] == pytest.approx(np.sqrt(160))
    assert isinstance(results["R2"], float)


def test_classification_metrics():
    # Arrange
    y_true = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 1, 0, 0, 0]

    y_proba = [0.9, 0.1, 0.4, 0.8, 0.7,
               0.2, 0.85, 0.1, 0.3, 0.2]

    # Act
    results = classification_metrics(y_true, y_pred, y_proba)

    # Assert
    assert results["accuracy"] == pytest.approx(0.7)
    assert results["precision"] == pytest.approx(0.75)
    assert results["recall"] == pytest.approx(0.6)
    assert results["f1"] == pytest.approx(2 / 3)

    assert results["confusion_matrix"] == [
        [4, 1],
        [2, 3]
    ]

    assert results["roc_auc"] is not None
    assert results["pr_auc"] is not None


def test_clustering_metrics():
    # Arrange: two groups of observations
    X = [
        [0, 0],
        [0, 1],
        [1, 0],
        [10, 10],
        [10, 11],
        [11, 10]
    ]

    labels = [0, 0, 0, 1, 1, 1]

    # Act
    results = clustering_metrics(X, labels)

    # Assert
    assert results["n_clusters"] == 2
    assert results["min_cluster_percentage"] == pytest.approx(50.0)
    assert results["max_cluster_percentage"] == pytest.approx(50.0)

    assert results["silhouette"] is not None
    assert results["davies_bouldin"] is not None
