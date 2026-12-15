import numpy as np
import pytest

from sklearn.metrics import silhouette_score, davies_bouldin_score

from src.evaluation.metrics import clustering_metrics


def test_shared_clustering_metrics_match_direct_calculations():
    # Small dataset with two clearly separated clusters
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
        [10, 10],
        [10, 11],
        [11, 10],
        [11, 11],
    ])

    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    # Your shared evaluation function
    shared = clustering_metrics(X, labels)

    # Direct calculations matching the clustering member's helpers
    unique_labels, counts = np.unique(labels, return_counts=True)
    percentages = counts / len(labels) * 100

    direct = {
        "n_clusters": len(unique_labels),
        "min_cluster_percentage": np.min(percentages),
        "max_cluster_percentage": np.max(percentages),
        "silhouette": silhouette_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
    }

    # Compare results
    assert shared["n_clusters"] == direct["n_clusters"]

    assert shared["min_cluster_percentage"] == pytest.approx(
        direct["min_cluster_percentage"]
    )
    assert shared["max_cluster_percentage"] == pytest.approx(
        direct["max_cluster_percentage"]
    )
    assert shared["silhouette"] == pytest.approx(direct["silhouette"])
    assert shared["davies_bouldin"] == pytest.approx(
        direct["davies_bouldin"]
    )
