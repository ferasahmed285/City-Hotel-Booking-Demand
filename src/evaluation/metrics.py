
import numpy as np
# sklearn provides ready-made formulas for regression, classification, and clustering metrics.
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
    """
    Calculate regression evaluation metrics.

    MAE, MSE, and RMSE are errors: target = 0.
    R2 is an explained-variance score: target = 1.
    """

    # MAE is the average absolute difference between actual and predicted values.
    # Optimal = 0; lower is better.
    mae = mean_absolute_error(y_true, y_pred)
    # MSE squares the errors, which gives larger mistakes more weight.
    # Optimal = 0; lower is better.
    mse = mean_squared_error(y_true, y_pred)
    # RMSE converts MSE back to the original unit of the target values.
    # Optimal = 0; lower is better.
    rmse = np.sqrt(mse)
    # R2 shows how much of the target variation the model explains.
    # Optimal = 1; higher is better. Negative values mean worse than predicting the mean.
    r2 = r2_score(y_true, y_pred)

    # Return plain Python floats so the metrics are easy to store or serialize.
    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2)
    }
#none: if y_score is None, then roc_auc and pr_auc will be None
def classification_metrics(y_true, y_pred, y_score=None):
    """
    Evaluate binary cancellation predictions.

    Positive class: 1 (canceled).
    Negative class: 0 (not canceled).

    Accuracy, precision, recall, F1, ROC-AUC, and PR-AUC all range from 0 to 1.
    For these metrics, target = 1 and higher is better.
    """
    # Label-based metrics compare the predicted class with the actual class.
    results = {
        # Accuracy: fraction of all bookings predicted correctly. Target = 1.
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # Precision: of predicted cancellations, fraction that were canceled. Target = 1.
        #return 0 if division by 0
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        # Recall: of actual cancellations, fraction detected. Target = 1.
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        # F1: balance of precision and recall. Target = 1.
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        # Perfect confusion matrix: [[TN, FP], [FN, TP]] = [[correct 0, 0], [0, correct 1]].
        "confusion_matrix": confusion_matrix(
            #make sure the matrix 2x2 with labels 0 and 1 not canceled and canceled
            y_true, y_pred, labels=[0, 1]
            #converts that array into a normal Python list.
        ).tolist(),
        #initially none bec the code gonna still check if y_score is not None
        "roc_auc": None,
        "pr_auc": None,
    }

    # Probability-based metrics need scores and both target classes.
    if y_score is not None:
        # Check if y_true has exactly two unique classes (binary classification).
        if len(np.unique(y_true)) == 2:
            # ROC-AUC measures how well the model distinguishes canceled bookings from non-canceled 
            #bookings across different classification thresholds.
            # Optimal = 1; higher is better. 0.5 is random and less than 0.5 is worse than random.
            results["roc_auc"] = float(
                roc_auc_score(y_true, y_score)
            )
            # PR-AUC summarizes precision and recall trade-offs, particularly useful for cancellation detection when classes are imbalanced.
            # Optimal = 1; higher is better, especially for an imbalanced positive class.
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

    Silhouette: target = 1 (range -1 to 1); higher is better.
    Davies-Bouldin: target = 0; lower is better.
    n_clusters and cluster percentages have no universal target; choose by context and stability.
    """

    # Convert inputs to NumPy arrays for consistent shape and length checks.
    X = np.asarray(X)
    labels = np.asarray(labels)

    # Clustering metrics require a 2D feature matrix.
    if X.ndim != 2:
        raise ValueError("X must be a 2D feature matrix.")

    # Each row in X must have one cluster label.
    if labels.ndim != 1:
        raise ValueError("labels must be a 1D array.")

    if len(X) != len(labels):
        raise ValueError("X and labels must have equal lengths.")

    n_samples = len(labels)

    if n_samples == 0:
        raise ValueError("X and labels cannot be empty.")

    # Count the number of observations in each cluster: unique labels and their counts.
    unique_labels, cluster_counts = np.unique(
        labels, return_counts=True
    )

    n_clusters = len(unique_labels)

    # Calculate cluster-size percentages
    cluster_percentages = cluster_counts / n_samples * 100

    results = {
        # This is the discovered number of groups; no universal optimal value.
        "n_clusters": int(n_clusters),
        # Percentage of the smallest cluster:A smaller minimum percentage means one or more groups are smaller than others.
        "min_cluster_percentage": float(np.min(cluster_percentages)),
        #	Percentage of the largest cluster: Cluster percentages help detect imbalance; target depends on the business goal.
        "max_cluster_percentage": float(np.max(cluster_percentages)),
        # Silhouette: Measures clustering quality, is None until there are at least 2 and fewer than n_samples clusters.
        "silhouette": None,
        # Davies-Bouldin: clustering quality metric, is None until there are at least 2 and fewer than n_samples clusters.
        "davies_bouldin": None,
    }

    # Calculate metrics only when at least two clusters exist
    if 2 <= n_clusters < n_samples:

        # Silhouette compares cluster separation with cluster cohesion.
        # Optimal = 1; 0 means overlap and negative means likely wrong assignments.
        results["silhouette"] = float(
            silhouette_score(
                X,
                labels,
                # use max sample_size of 2000 or n_samples if less than 2000 to speed up computation
                sample_size=min(2000, n_samples),
                #random sampling
                random_state=42
            )
        )

        # Davies-Bouldin measures average within-cluster scatter versus cluster separation.
        # Optimal = 0; lower is better.
        results["davies_bouldin"] = float(
            davies_bouldin_score(X, labels)
        )

    return results