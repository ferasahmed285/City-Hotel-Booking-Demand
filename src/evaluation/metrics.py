
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    silhouette_score,
    davies_bouldin_score
)


def regression_metrics(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2)
    }

def classification_metrics(y_true, y_pred, y_score=None):
    """
    Evaluate binary cancellation predictions.

    Positive class: 1 (canceled).
    Negative class: 0 (not canceled).
    """
    results = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "roc_auc": None,
        "pr_auc": None,
    }

    if y_score is not None:
        if len(np.unique(y_true)) == 2:
            results["roc_auc"] = float(
                roc_auc_score(y_true, y_score)
            )
            results["pr_auc"] = float(
                average_precision_score(y_true, y_score)
            )

    return results


def clustering_metrics(X, labels):
    """
    Evaluate K-Means or Agglomerative clustering.

    X: Numerical, preprocessed feature matrix.
    labels: Cluster assignment for each row.

    Returns clustering quality metrics and cluster-size statistics.
    """

    X = np.asarray(X)
    labels = np.asarray(labels)

    if X.ndim != 2:
        raise ValueError("X must be a 2D feature matrix.")

    if labels.ndim != 1:
        raise ValueError("labels must be a 1D array.")

    if len(X) != len(labels):
        raise ValueError("X and labels must have equal lengths.")

    n_samples = len(labels)

    if n_samples == 0:
        raise ValueError("X and labels cannot be empty.")

    # Count the number of observations in each cluster
    unique_labels, cluster_counts = np.unique(
        labels, return_counts=True
    )

    n_clusters = len(unique_labels)

    # Calculate cluster-size percentages
    cluster_percentages = cluster_counts / n_samples * 100

    results = {
        "n_clusters": int(n_clusters),
        "min_cluster_percentage": float(np.min(cluster_percentages)),
        "max_cluster_percentage": float(np.max(cluster_percentages)),
        "silhouette": None,
        "davies_bouldin": None,
    }

    # Calculate metrics only when at least two clusters exist
    if 2 <= n_clusters < n_samples:

        results["silhouette"] = float(
            silhouette_score(
                X,
                labels,
                sample_size=min(2000, n_samples),
                random_state=42
            )
        )

        results["davies_bouldin"] = float(
            davies_bouldin_score(X, labels)
        )

    return results