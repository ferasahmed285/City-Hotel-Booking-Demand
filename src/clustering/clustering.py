# ============================================================
# HOTEL BOOKING DEMAND - CLUSTERING ANALYSIS
# Member 4 - Milestone 2
#
# Algorithms:
# 1. K-Means
# 2. Agglomerative Clustering
# 3. Gaussian Mixture Model
#
# FINAL K-MEANS K IS FIXED = 4
#
# All plots are saved without displaying.
# Models and preprocessing objects are saved for inference.
# Every execution uses a separate output directory.
# A stable summary.json manifest points to the latest run.
# ============================================================

import warnings
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from src.evaluation.metrics import clustering_metrics

from scipy.cluster.hierarchy import linkage, dendrogram

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from src.data.load import load_h2
from src.data.split import load_split
from src.evaluation.logger import log_experiment

warnings.filterwarnings("ignore")


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def to_dense_array(data):
    """Convert sparse or dense data to a NumPy array."""

    if hasattr(data, "toarray"):
        data = data.toarray()

    return np.asarray(data, dtype=float)


def get_metric_sample(X, max_sample, random_state):
    """Create a reproducible sample from training data."""

    if len(X) <= max_sample:
        return X, np.arange(len(X))

    rng = np.random.default_rng(random_state)

    indices = rng.choice(
        len(X),
        size=max_sample,
        replace=False
    )

    return X[indices], indices


def evaluate_clustering(X, labels):
    """Adapt Member 5's shared clustering metrics to this module's schema."""

    metrics = clustering_metrics(X, labels)

    return {
        "Silhouette": (
            float(metrics["silhouette"])
            if metrics["silhouette"] is not None
            else np.nan
        ),
        "DaviesBouldin": (
            float(metrics["davies_bouldin"])
            if metrics["davies_bouldin"] is not None
            else np.nan
        ),
        "SmallestClusterPercentage": float(
            metrics["min_cluster_percentage"]
        ),
        "LargestClusterPercentage": float(
            metrics["max_cluster_percentage"]
        ),
        "NumberOfClusters": int(metrics["n_clusters"])
    }


def cluster_size_statistics(labels):
    """Calculate cluster-size percentages."""

    percentages = (
        pd.Series(labels)
        .value_counts(normalize=True)
        * 100
    )

    return {
        "SmallestClusterPercentage": float(percentages.min()),
        "LargestClusterPercentage": float(percentages.max()),
        "NumberOfClusters": int(percentages.size)
    }


def check_cluster_balance(row, min_percentage, max_percentage):
    """Check whether a clustering result meets size criteria."""

    return bool(
        row["SmallestClusterPercentage"] >= min_percentage
        and
        row["LargestClusterPercentage"] <= max_percentage
    )


def add_composite_ranking(data, metric_columns, weights=None):
    """
    Rank configurations using multiple metrics.
    Lower CompositeScore indicates a better ranking.
    """

    result = data.copy()

    if weights is None:
        weights = {
            column: 1.0
            for column in metric_columns
        }

    total_score = pd.Series(0.0, index=result.index)
    total_weight = 0.0

    for column in metric_columns:

        if column not in result.columns:
            continue

        weight = weights.get(column, 1.0)

        if weight <= 0:
            continue

        ascending = column in [
            "DaviesBouldin",
            "BIC",
            "LargestClusterPercentage"
        ]

        ranks = result[column].rank(
            method="average",
            ascending=ascending,
            na_option="bottom"
        )

        total_score += ranks * weight
        total_weight += weight

    if total_weight == 0:
        result["CompositeScore"] = np.nan
    else:
        result["CompositeScore"] = total_score / total_weight

    return result



def balanced_refine_labels(X, initial_labels, min_percentage=5.0,
                           max_percentage=60.0, max_iter=30):
    """Refine hierarchical labels using capacity-constrained centroid assignment.

    The initial hierarchy supplies the starting centroids. Points are then
    reassigned to those centroids while enforcing minimum and maximum cluster
    capacities. This is a constrained refinement step, not vanilla
    AgglomerativeClustering output.
    """
    X = np.asarray(X, dtype=float)
    initial_labels = np.asarray(initial_labels)
    cluster_ids = np.sort(np.unique(initial_labels))
    n_samples = len(X)
    n_clusters = len(cluster_ids)

    min_count = int(np.ceil(n_samples * min_percentage / 100.0))
    max_count = int(np.floor(n_samples * max_percentage / 100.0))

    if n_clusters * min_count > n_samples:
        raise ValueError("Minimum cluster-size constraint is infeasible for this K.")
    if n_clusters * max_count < n_samples:
        raise ValueError("Maximum cluster-size constraint is infeasible for this K.")

    centroids = np.vstack([
        X[initial_labels == cluster_id].mean(axis=0)
        for cluster_id in cluster_ids
    ])
    labels = np.zeros(n_samples, dtype=int)

    for _ in range(max_iter):
        distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        # Assign high-confidence points first; every cluster has a hard cap.
        sorted_distances = np.sort(distances, axis=1)
        margins = (sorted_distances[:, 1] - sorted_distances[:, 0]
                   if n_clusters > 1 else np.zeros(n_samples))
        point_order = np.argsort(-margins)
        counts = np.zeros(n_clusters, dtype=int)
        new_labels = np.full(n_samples, -1, dtype=int)

        for point_idx in point_order:
            for cluster_idx in np.argsort(distances[point_idx]):
                if counts[cluster_idx] < max_count:
                    new_labels[point_idx] = cluster_idx
                    counts[cluster_idx] += 1
                    break

        # Repair under-sized clusters by moving the least-cost points from
        # donor clusters that remain above the minimum capacity.
        for target_idx in range(n_clusters):
            while counts[target_idx] < min_count:
                donors = np.where(counts > min_count)[0]
                if len(donors) == 0:
                    raise RuntimeError("Could not satisfy minimum cluster-size constraint.")
                donor_points = np.where(np.isin(new_labels, donors))[0]
                move_cost = (distances[donor_points, target_idx]
                             - distances[donor_points, new_labels[donor_points]])
                best_position = int(np.argmin(move_cost))
                point_idx = int(donor_points[best_position])
                donor_idx = int(new_labels[point_idx])
                new_labels[point_idx] = target_idx
                counts[donor_idx] -= 1
                counts[target_idx] += 1

        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        centroids = np.vstack([
            X[labels == cluster_idx].mean(axis=0)
            for cluster_idx in range(n_clusters)
        ])

    final_counts = np.bincount(labels, minlength=n_clusters)
    if final_counts.min() < min_count or final_counts.max() > max_count:
        raise RuntimeError("Balanced refinement did not satisfy cluster-size constraints.")

    # Keep the original hierarchical cluster IDs for traceability.
    id_map = {idx: cluster_ids[idx] for idx in range(n_clusters)}
    refined_labels = np.asarray([id_map[int(label)] for label in labels])
    return refined_labels


def prepare_new_bookings(new_data, feature_config, missing_values):
    """
    Apply the same feature engineering used during training.
    """

    data = new_data.copy()
    data.columns = data.columns.str.strip()

    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = (
            data[col]
            .astype("string")
            .str.strip()
        )

    data = data.replace(missing_values, np.nan)

    # TotalStay
    if feature_config["total_stay"]["enabled"]:

        columns = feature_config["total_stay"]["columns"]

        if all(col in data.columns for col in columns):

            data["TotalStay"] = (
                pd.to_numeric(data[columns[0]], errors="coerce")
                +
                pd.to_numeric(data[columns[1]], errors="coerce")
            )

    # TotalGuests
    if feature_config["total_guests"]["enabled"]:

        columns = feature_config["total_guests"]["columns"]

        if all(col in data.columns for col in columns):

            for col in columns:
                data[col] = pd.to_numeric(
                    data[col],
                    errors="coerce"
                )

            data["TotalGuests"] = (
                data[columns[0]].fillna(0)
                + data[columns[1]].fillna(0)
                + data[columns[2]].fillna(0)
            )

    # HasCompany
    if feature_config["has_company"]["enabled"]:

        source = feature_config["has_company"]["source_column"]

        if source in data.columns:
            data["HasCompany"] = data[source].notna().astype(int)

    # HasAgent
    if feature_config["has_agent"]["enabled"]:

        source = feature_config["has_agent"]["source_column"]

        if source in data.columns:
            data["HasAgent"] = data[source].notna().astype(int)

    # HasSpecialRequests
    if feature_config["has_special_requests"]["enabled"]:

        source = feature_config["has_special_requests"]["source_column"]

        if source in data.columns:

            requests = pd.to_numeric(
                data[source],
                errors="coerce"
            ).fillna(0)

            data["HasSpecialRequests"] = (requests > 0).astype(int)

    return data


def predict_new_bookings(new_data, model_bundle, algorithm="kmeans"):
    """
    Predict clusters for new bookings.

    K-Means and GMM use native predict(). Agglomerative uses nearest
    cluster centroid because AgglomerativeClustering has no predict().
    """
    algorithm = str(algorithm).strip().lower()
    if algorithm not in {"kmeans", "gmm", "agglomerative"}:
        raise ValueError(
            "algorithm must be 'kmeans', 'gmm', or 'agglomerative'."
        )

    data = prepare_new_bookings(
        new_data,
        model_bundle["feature_engineering"],
        model_bundle["missing_values"]
    )
    feature_columns = model_bundle["feature_columns"]
    missing = [col for col in feature_columns if col not in data.columns]
    if missing:
        raise ValueError(
            "New booking data is missing required features: "
            + ", ".join(missing)
        )

    X_new = data[feature_columns].copy()
    X_new_processed = to_dense_array(
        model_bundle["preprocessor"].transform(X_new)
    )
    if not np.isfinite(X_new_processed).all():
        raise ValueError("New data preprocessing produced invalid values.")

    if algorithm == "kmeans":
        model = model_bundle.get("final_kmeans")
        if model is None:
            raise ValueError("The bundle does not contain a K-Means model.")
        predictions = model.predict(X_new_processed)
        assignment_method = "KMeans.predict"

    elif algorithm == "gmm":
        model = model_bundle.get("selected_gmm")
        if model is None:
            raise ValueError("No selected GMM model exists in this bundle.")
        predictions = model.predict(X_new_processed)
        assignment_method = "GaussianMixture.predict"

    else:
        centroids = model_bundle.get("agglomerative_centroids")
        cluster_ids = model_bundle.get("agglomerative_cluster_ids")
        if centroids is None or cluster_ids is None:
            raise ValueError(
                "No selected Agglomerative centroids exist in this bundle."
            )

        centroids = np.asarray(centroids, dtype=float)
        cluster_ids = np.asarray(cluster_ids)
        if (
            centroids.ndim != 2
            or centroids.shape[0] != len(cluster_ids)
            or centroids.shape[1] != X_new_processed.shape[1]
        ):
            raise ValueError(
                "Agglomerative centroids do not match the feature dimensions."
            )

        distances = (
            (X_new_processed[:, None, :] - centroids[None, :, :]) ** 2
        ).sum(axis=2)
        predictions = cluster_ids[np.argmin(distances, axis=1)]
        assignment_method = "Nearest Agglomerative cluster centroid"

    result = data.copy()
    result["PredictedCluster"] = predictions
    result["PredictionAlgorithm"] = algorithm
    result["AssignmentMethod"] = assignment_method
    return result


def load_model_bundle(model_bundle_path):
    """Load and validate a saved clustering model bundle."""
    model_bundle_path = Path(model_bundle_path)
    if not model_bundle_path.is_file():
        raise FileNotFoundError(
            f"Model bundle was not found: {model_bundle_path}"
        )
    bundle = joblib.load(model_bundle_path)
    required = [
        "preprocessor", "final_kmeans", "feature_columns",
        "feature_engineering", "missing_values"
    ]
    missing = [key for key in required if key not in bundle]
    if missing:
        raise ValueError(
            "Incomplete model bundle. Missing keys: " + ", ".join(missing)
        )
    return bundle


def save_cluster_profiles(
    data,
    labels,
    k,
    output_dir,
    numerical_features,
    categorical_features,
    prefix="final"
):
    """Save cluster sizes and cluster profiles."""

    profile_data = data.copy()
    profile_data["Cluster"] = np.asarray(labels)

    # Cluster sizes
    cluster_sizes = (
        profile_data["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Count")
    )

    cluster_sizes["Percentage"] = (
        100 * cluster_sizes["Count"] / len(profile_data)
    )

    cluster_sizes.to_csv(
        output_dir / f"{prefix}_cluster_sizes_k{k}.csv",
        index=False
    )

    # Numerical summaries
    numeric_cols = [
        col for col in numerical_features
        if col in profile_data.columns
    ]

    if numeric_cols:

        numeric_medians = (
            profile_data
            .groupby("Cluster")[numeric_cols]
            .median()
        )

        numeric_means = (
            profile_data
            .groupby("Cluster")[numeric_cols]
            .mean()
        )

        numeric_medians.to_csv(
            output_dir / f"{prefix}_numeric_medians_k{k}.csv"
        )

        numeric_means.to_csv(
            output_dir / f"{prefix}_numeric_means_k{k}.csv"
        )

    # Categorical modes
    categorical_rows = []

    for cluster_id, group in profile_data.groupby("Cluster"):

        for col in categorical_features:

            if col not in group.columns:
                continue

            modes = group[col].mode(dropna=True)

            categorical_rows.append({
                "Cluster": cluster_id,
                "Feature": col,
                "Mode": (
                    str(modes.iloc[0])
                    if not modes.empty
                    else "Unknown"
                )
            })

    categorical_profile = pd.DataFrame(categorical_rows)

    categorical_profile.to_csv(
        output_dir / f"{prefix}_categorical_modes_k{k}.csv",
        index=False
    )

    # Cluster assignments
    assignments = pd.DataFrame({
        "RowIndex": data["OriginalRowIndex"].to_numpy(),
        "Cluster": np.asarray(labels),
        "DataSplit": data["DataSplit"].to_numpy()
    })

    assignments.to_csv(
        output_dir / f"{prefix}_assignments_k{k}.csv",
        index=False
    )

    return cluster_sizes


def write_clustering_manifest(
    base_dir,
    base_output_dir,
    output_dir,
    n_rows_used,
    selected_features_path,
    metrics_path,
    k_selection_path,
    selected_k,
    min_k,
    max_k,
    models_dir,
    selected_agg_k=None,
    selected_agg_linkage=None,
    agg_selection_status=None
):
    """
    Write the stable manifest used by Member 6.

    The manifest is saved in the base clustering output folder.
    Its file paths point to the latest timestamped run folder.
    Only existing output files are included.
    """

    def relative_path(path):
        return Path(path).resolve().relative_to(
            Path(base_dir).resolve()
        ).as_posix()

    def existing_file(path):
        path = Path(path)

        if path.exists() and path.is_file():
            return relative_path(path)

        return None

    figures = {
        "pca_2d": existing_file(
            output_dir / "final_clusters_pca.png"
        ),
        "dendrogram": existing_file(
            output_dir / "agglomerative_dendrogram.png"
        ),
        "elbow": existing_file(
            output_dir / "kmeans_elbow.png"
        ),
        "silhouette": existing_file(
            output_dir / "kmeans_silhouette.png"
        )
    }

    # Omit figure keys if their files do not exist.
    figures = {
        key: value
        for key, value in figures.items()
        if value is not None
    }

    profiles = {
        "numeric": existing_file(
            output_dir / f"final_numeric_means_k{selected_k}.csv"
        ),
        "categorical": existing_file(
            output_dir / f"final_categorical_modes_k{selected_k}.csv"
        ),
        "sizes": existing_file(
            output_dir / f"final_cluster_sizes_k{selected_k}.csv"
        )
    }

    missing_profiles = [
        key for key, value in profiles.items()
        if value is None
    ]

    if missing_profiles:
        raise FileNotFoundError(
            "Required cluster profile files are missing: "
            + ", ".join(missing_profiles)
        )

    feature_subset = existing_file(selected_features_path)
    metrics_table = existing_file(metrics_path)
    k_selection_table = existing_file(k_selection_path)

    if feature_subset is None:
        raise FileNotFoundError(
            "Selected clustering features file was not found."
        )

    if metrics_table is None:
        raise FileNotFoundError(
            "Algorithm comparison table was not found."
        )

    if k_selection_table is None:
        raise FileNotFoundError(
            "K-selection table was not found."
        )

    models = {
        "preprocessor": existing_file(models_dir / "preprocessor.joblib"),
        "kmeans": existing_file(
            models_dir / f"final_kmeans_k{selected_k}.joblib"
        ),
        "pca": existing_file(models_dir / "pca.joblib"),
        "model_bundle": existing_file(
            models_dir / "clustering_model_bundle.joblib"
        ),
        "feature_schema": existing_file(models_dir / "feature_schema.json")
    }

    if selected_agg_k is not None:
        models["agglomerative"] = existing_file(
            models_dir / "selected_agglomerative.joblib"
        )
    if (models_dir / "selected_gmm.joblib").exists():
        models["gmm"] = existing_file(models_dir / "selected_gmm.joblib")

    missing_models = [
        key for key, value in models.items() if value is None
    ]
    if missing_models:
        raise FileNotFoundError(
            "Required model artifacts are missing: "
            + ", ".join(missing_models)
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace(
            "+00:00",
            "Z"
        ),
        "n_rows_used": int(n_rows_used),
        "feature_subset": feature_subset,
        "selected_algorithm": "KMeans",
        "selected_k": int(selected_k),
        "selected_agglomerative": {
            "k": int(selected_agg_k) if selected_agg_k is not None else None,
            "linkage": selected_agg_linkage,
            "selection_status": agg_selection_status
        },
        "selection_reason": (
            "K=4 is the fixed project decision for the final K-Means "
            "model. Other K values are evaluated for diagnostic "
            "comparison and do not replace the predetermined value."
        ),
        "algorithms_compared": [
            "KMeans",
            "Agglomerative",
            "GMM"
        ],
        "metrics_table": metrics_table,
        "k_selection": {
            "table": k_selection_table,
            "selected_k": int(selected_k),
            "range": [
                int(min_k),
                int(max_k)
            ]
        },
        "figures": figures,
        "profiles": profiles,
        "models": models
    }

    # Verify that all paths included in the manifest exist.
    paths_to_check = [
        manifest["feature_subset"],
        manifest["metrics_table"],
        manifest["k_selection"]["table"]
    ]

    paths_to_check.extend(manifest["figures"].values())
    paths_to_check.extend(manifest["profiles"].values())
    paths_to_check.extend(manifest["models"].values())

    for path in paths_to_check:

        absolute_path = Path(base_dir) / path

        if not absolute_path.is_file():
            raise FileNotFoundError(
                f"Manifest references a missing file: {path}"
            )

    base_output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = base_output_dir / "summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nManifest created successfully:")
    print(summary_path.resolve())

    return summary_path


# ============================================================
# 2. MAIN CLUSTERING PIPELINE
# ============================================================

def run_clustering(CONFIG):

    if not isinstance(CONFIG, dict):
        raise ValueError("Invalid configuration file.")

    BASE_DIR = Path(__file__).resolve().parents[2]

    REQUIRED_SECTIONS = [
        "project", "data", "split", "paths", "random",
        "cleaning", "feature_engineering", "features",
        "preprocessing", "outliers", "analysis", "plots",
        "kmeans", "stability", "feature_decisions",
        "gmm", "dendrogram"
    ]

    missing_sections = [
        section for section in REQUIRED_SECTIONS
        if section not in CONFIG
    ]

    if missing_sections:
        raise ValueError(
            "Missing configuration sections: "
            + ", ".join(missing_sections)
        )

    print("Configuration loaded successfully.")

    # ========================================================
    # 3. CONFIGURATION VARIABLES
    # ========================================================

    RANDOM_STATE = CONFIG["random"]["random_state"]
    RANDOM_SEEDS = CONFIG["random"]["seeds"]

    DATA_FILE = BASE_DIR / CONFIG["data"]["path"]
    SPLIT_FILE = BASE_DIR / CONFIG["split"]["path"]

    BASE_OUTPUT_DIR = BASE_DIR / CONFIG["paths"]["output_dir"]

    RUN_TIMESTAMP = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    OUTPUT_DIR = BASE_OUTPUT_DIR / f"run_{RUN_TIMESTAMP}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    MODELS_DIR = OUTPUT_DIR / "models"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    MAX_METRIC_SAMPLE = CONFIG["analysis"]["max_metric_sample"]
    MAX_PCA_SAMPLE = CONFIG["analysis"]["max_pca_sample"]

    MAX_AGGLOMERATIVE_SAMPLE = (
        CONFIG["analysis"]["max_agglomerative_sample"]
    )

    PLOT_DPI = CONFIG["plots"]["dpi"]

    # ========================================================
    # 4. ALGORITHM CONFIGURATION
    # ========================================================

    BASELINE_K = CONFIG["kmeans"]["baseline_k"]

    MIN_K = CONFIG["kmeans"]["optimization"]["min_k"]
    MAX_K = CONFIG["kmeans"]["optimization"]["max_k"]

    # Final K-Means K is fixed by the project decision.
    FIXED_K = 4
    best_k = FIXED_K

    MIN_ARI_MEAN = CONFIG["kmeans"]["selection"]["min_ari_mean"]
    MIN_ARI = CONFIG["kmeans"]["selection"]["min_ari"]

    MIN_CLUSTER_PERCENTAGE = float(
        CONFIG["kmeans"]["selection"].get(
            "min_cluster_percentage", 1.0
        )
    )

    MAX_CLUSTER_PERCENTAGE = float(
        CONFIG["kmeans"]["selection"].get(
            "max_cluster_percentage", 80.0
        )
    )

    KMEANS_N_INIT_OPTIMIZATION = (
        CONFIG["kmeans"]["n_init"]["optimization"]
    )

    KMEANS_N_INIT_FINAL = (
        CONFIG["kmeans"]["n_init"]["final"]
    )

    KMEANS_N_INIT_STABILITY = (
        CONFIG["kmeans"]["n_init"]["stability"]
    )

    STABILITY_K_VALUES = list(range(MIN_K, MAX_K + 1))

    # Agglomerative
    AGG_LINKAGE_METHODS = (
        CONFIG["analysis"]["agglomerative"]["linkage_methods"]
    )

    AGG_MIN_K = CONFIG["analysis"]["agglomerative"]["min_k"]
    AGG_MAX_K = CONFIG["analysis"]["agglomerative"]["max_k"]

    # GMM
    GMM_BASELINE_COMPONENTS = CONFIG["gmm"]["baseline_components"]

    GMM_BASELINE_COVARIANCE = CONFIG["gmm"].get(
        "baseline_covariance_type", "diag"
    )

    GMM_MIN_COMPONENTS = (
        CONFIG["gmm"]["optimization"]["min_components"]
    )

    GMM_MAX_COMPONENTS = (
        CONFIG["gmm"]["optimization"]["max_components"]
    )

    GMM_COVARIANCE_TYPES = (
        CONFIG["gmm"]["optimization"]["covariance_types"]
    )

    GMM_REG_COVAR = CONFIG["gmm"]["reg_covar"]
    GMM_N_INIT = CONFIG["gmm"]["n_init"]
    GMM_MAX_ITER = CONFIG["gmm"]["max_iter"]

    # Other analysis
    DENDROGRAM_SAMPLE_SIZE = CONFIG["dendrogram"]["sample_size"]
    DENDROGRAM_LINKAGE = CONFIG["dendrogram"]["linkage_method"]
    DENDROGRAM_METRIC = CONFIG["dendrogram"]["metric"]

    GUEST_COLUMNS = CONFIG["cleaning"]["guest_columns"]
    ADR_MIN = CONFIG["cleaning"]["adr_min"]
    ADR_MAX = CONFIG["cleaning"]["adr_max"]
    MISSING_VALUES = CONFIG["cleaning"]["missing_values"]

    IQR_MULTIPLIER = CONFIG["outliers"]["iqr_multiplier"]
    LOG_SKEWNESS_THRESHOLD = (
        CONFIG["outliers"]["log_skewness_threshold"]
    )
    LOG_CANDIDATES = CONFIG["outliers"]["log_candidates"]

    PCA_COMPONENTS = CONFIG["analysis"]["pca"]["components"]

    # ========================================================
    # 5. CONFIGURATION VALIDATION
    # ========================================================

    if MIN_K < 2 or MIN_K > MAX_K:
        raise ValueError("Invalid K-Means analysis range.")

    if not MIN_K <= FIXED_K <= MAX_K:
        raise ValueError(
            f"Fixed K={FIXED_K} must be within the configured range."
        )

    if not MIN_K <= BASELINE_K <= MAX_K:
        raise ValueError("Baseline K is outside the analysis range.")

    if AGG_MIN_K > AGG_MAX_K:
        raise ValueError("Invalid Agglomerative K range.")

    if GMM_MIN_COMPONENTS > GMM_MAX_COMPONENTS:
        raise ValueError("Invalid GMM components range.")

    if MIN_CLUSTER_PERCENTAGE < 0:
        raise ValueError("Invalid minimum cluster percentage.")

    if MAX_CLUSTER_PERCENTAGE > 100:
        raise ValueError("Invalid maximum cluster percentage.")

    if MIN_CLUSTER_PERCENTAGE >= MAX_CLUSTER_PERCENTAGE:
        raise ValueError("Invalid cluster balance thresholds.")

    print("Configuration variables loaded.")
    print(f"Final K-Means K is fixed at: {FIXED_K}")
    print(f"K-Means analysis range: {MIN_K} to {MAX_K}")
    print("Output directory:", OUTPUT_DIR)

    # ========================================================
    # 6. LOAD DATA AND SHARED SPLIT
    # ========================================================

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Shared split not found: {SPLIT_FILE}")

    df = load_h2(DATA_FILE)

    print("\nOriginal dataset shape:", df.shape)

    df["OriginalRowIndex"] = np.arange(len(df))

    SPLIT = load_split(SPLIT_FILE)

    if SPLIT.n_rows != len(df):
        raise ValueError(
            "Shared split size does not match original dataset."
        )

    train_set = set(SPLIT.train_idx)
    validation_set = set(SPLIT.validation_idx)
    test_set = set(SPLIT.test_idx)

    if train_set.intersection(validation_set):
        raise ValueError("Training and validation indices overlap.")

    if train_set.intersection(test_set):
        raise ValueError("Training and test indices overlap.")

    if validation_set.intersection(test_set):
        raise ValueError("Validation and test indices overlap.")

    if len(train_set | validation_set | test_set) != len(df):
        raise ValueError(
            "Shared split does not cover the original dataset."
        )

    print("\nShared split loaded successfully.")
    print("Training rows:", len(SPLIT.train_idx))
    print("Validation rows:", len(SPLIT.validation_idx))
    print("Test rows:", len(SPLIT.test_idx))

    # ========================================================
    # 7. DATA CLEANING
    # ========================================================

    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
        )

    df = df.replace(MISSING_VALUES, np.nan)

    # Remove bookings with no guests.
    if (
        CONFIG["cleaning"]["remove_no_guest_bookings"]
        and all(col in df.columns for col in GUEST_COLUMNS)
    ):

        for col in GUEST_COLUMNS:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        total_guests = (
            df["Adults"].fillna(0)
            + df["Children"].fillna(0)
            + df["Babies"].fillna(0)
        )

        no_guests = total_guests == 0

        print(
            "\nRows removed because there were no guests:",
            int(no_guests.sum())
        )

        df = df.loc[~no_guests].copy()

    # Validate ADR.
    if (
        CONFIG["cleaning"]["validate_adr"]
        and "ADR" in df.columns
    ):

        df["ADR"] = pd.to_numeric(
            df["ADR"],
            errors="coerce"
        )

        invalid_adr = (
            df["ADR"].notna()
            & (
                (df["ADR"] < ADR_MIN)
                | (df["ADR"] > ADR_MAX)
            )
        )

        print(
            "Invalid ADR rows removed:",
            int(invalid_adr.sum())
        )

        df = df.loc[~invalid_adr].copy()

    df = df.reset_index(drop=True)

    print("Cleaned dataset shape:", df.shape)

    # ========================================================
    # 8. FEATURE ENGINEERING
    # ========================================================

    feature_engineering = CONFIG["feature_engineering"]

    df = prepare_new_bookings(
        df,
        feature_engineering,
        MISSING_VALUES
    )

    print("\nFeature engineering completed.")

    # ========================================================
    # 9. SELECT CLUSTERING FEATURES
    # ========================================================

    numerical_features = CONFIG["features"]["numerical"].copy()
    categorical_features = CONFIG["features"]["categorical"].copy()
    excluded_features = CONFIG["features"]["excluded"].copy()

    numerical_features = [
        col for col in numerical_features
        if col in df.columns
    ]

    categorical_features = [
        col for col in categorical_features
        if col in df.columns
    ]

    clustering_features = numerical_features + categorical_features

    if len(clustering_features) < 2:
        raise ValueError(
            "Not enough clustering features were found."
        )

    print("\nNumerical features:")
    print(numerical_features)

    print("\nCategorical features:")
    print(categorical_features)

    print("\nExcluded features:")
    print(excluded_features)

    selected_features_path = (
        OUTPUT_DIR / "selected_clustering_features.csv"
    )

    pd.DataFrame({
        "Feature": clustering_features,
        "Type": [
            "Numerical" if col in numerical_features
            else "Categorical"
            for col in clustering_features
        ]
    }).to_csv(
        selected_features_path,
        index=False
    )

    X_cluster = df[clustering_features].copy()

    # ========================================================
    # 10. MAP SHARED SPLIT TO CLEANED DATA
    # ========================================================

    original_indices = df["OriginalRowIndex"].to_numpy()

    train_positions = np.flatnonzero(
        np.isin(original_indices, SPLIT.train_idx)
    )

    validation_positions = np.flatnonzero(
        np.isin(original_indices, SPLIT.validation_idx)
    )

    test_positions = np.flatnonzero(
        np.isin(original_indices, SPLIT.test_idx)
    )

    if (
        len(train_positions)
        + len(validation_positions)
        + len(test_positions)
        != len(df)
    ):
        raise ValueError(
            "Some cleaned rows do not belong to the shared split."
        )

    if (
        len(train_positions) == 0
        or len(validation_positions) == 0
        or len(test_positions) == 0
    ):
        raise ValueError(
            "One of the splits is empty after cleaning."
        )

    print("\nShared split after cleaning:")
    print("Training rows:", len(train_positions))
    print("Validation rows:", len(validation_positions))
    print("Test rows:", len(test_positions))

    X_train = X_cluster.iloc[train_positions].copy()
    X_validation = X_cluster.iloc[validation_positions].copy()
    X_test = X_cluster.iloc[test_positions].copy()

    # ========================================================
    # 11. SKEWNESS AND OUTLIER ANALYSIS
    # ========================================================

    print("\n" + "=" * 70)
    print("SKEWNESS AND OUTLIER ANALYSIS")
    print("=" * 70)

    numeric_analysis = df.select_dtypes(include=np.number)
    analysis_rows = []

    for col in numeric_analysis.columns:

        series = pd.to_numeric(
            numeric_analysis[col],
            errors="coerce"
        )

        valid = series.dropna()

        if valid.empty:
            continue

        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - IQR_MULTIPLIER * iqr
        upper_bound = q3 + IQR_MULTIPLIER * iqr

        outlier_mask = (
            (valid < lower_bound)
            | (valid > upper_bound)
        )

        analysis_rows.append({
            "Feature": col,
            "MissingCount": int(series.isna().sum()),
            "Skewness": float(valid.skew()),
            "Q1": float(q1),
            "Q3": float(q3),
            "IQR": float(iqr),
            "LowerBound": float(lower_bound),
            "UpperBound": float(upper_bound),
            "OutlierCount": int(outlier_mask.sum()),
            "OutlierPercentage": float(
                100 * outlier_mask.sum() / len(valid)
            )
        })

    skew_outlier_table = pd.DataFrame(analysis_rows)

    if not skew_outlier_table.empty:

        skew_outlier_table = skew_outlier_table.sort_values(
            by="Skewness",
            key=lambda values: values.abs(),
            ascending=False
        )

        print(skew_outlier_table.to_string(index=False))

        skew_outlier_table.to_csv(
            OUTPUT_DIR / "skewness_outlier_analysis.csv",
            index=False
        )

    # Outliers are identified but not automatically removed.

    # ========================================================
    # 12. NUMERICAL DISTRIBUTION PLOTS
    # ========================================================

    if numerical_features:

        n_cols = 3
        n_rows = int(np.ceil(len(numerical_features) / n_cols))

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(15, 4 * n_rows)
        )

        axes = np.asarray(axes).reshape(-1)

        for i, col in enumerate(numerical_features):

            values = pd.to_numeric(
                df[col],
                errors="coerce"
            ).dropna()

            axes[i].hist(
                values,
                bins=40,
                edgecolor="black"
            )

            axes[i].set_title(f"Distribution of {col}")
            axes[i].set_xlabel(col)
            axes[i].set_ylabel("Frequency")

        for i in range(len(numerical_features), len(axes)):
            axes[i].axis("off")

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "clustering_numeric_distributions.png",
            dpi=PLOT_DPI,
            bbox_inches="tight"
        )

        plt.close()

    # ========================================================
    # 13. PREPROCESSING
    # ========================================================

    log_features = []

    for col in LOG_CANDIDATES:

        if col not in numerical_features:
            continue

        values = pd.to_numeric(
            X_train[col],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        if (
            (values >= 0).all()
            and abs(values.skew()) > LOG_SKEWNESS_THRESHOLD
        ):
            log_features.append(col)

    regular_numeric_features = [
        col for col in numerical_features
        if col not in log_features
    ]

    print("\nFeatures using log1p:")
    print(log_features)

    print("\nOther numerical features:")
    print(regular_numeric_features)

    numeric_imputation_strategy = (
        CONFIG["preprocessing"]["numeric_imputation"]["strategy"]
    )

    regular_numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy=numeric_imputation_strategy)
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    log_numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy=numeric_imputation_strategy)
        ),
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy=CONFIG["preprocessing"]["categorical_imputation"]["strategy"],
                fill_value=CONFIG["preprocessing"]["categorical_imputation"]["fill_value"]
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown=CONFIG["preprocessing"]["one_hot_encoding"]["handle_unknown"],
                min_frequency=CONFIG["preprocessing"]["one_hot_encoding"]["min_frequency"]
            )
        )
    ])

    transformers = []

    if regular_numeric_features:
        transformers.append((
            "regular_numeric",
            regular_numeric_pipeline,
            regular_numeric_features
        ))

    if log_features:
        transformers.append((
            "log_numeric",
            log_numeric_pipeline,
            log_features
        ))

    if categorical_features:
        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_features
        ))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    # Fit only on training data.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation and test.
    X_validation_processed = preprocessor.transform(X_validation)
    X_test_processed = preprocessor.transform(X_test)

    # Transform all cleaned rows.
    X_processed = preprocessor.transform(X_cluster)

    X_train_processed = to_dense_array(X_train_processed)
    X_validation_processed = to_dense_array(X_validation_processed)
    X_test_processed = to_dense_array(X_test_processed)
    X_processed = to_dense_array(X_processed)

    for name, matrix in [
        ("Training", X_train_processed),
        ("Validation", X_validation_processed),
        ("Test", X_test_processed),
        ("All data", X_processed)
    ]:

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"{name} preprocessing produced NaN or infinite values."
            )

    print("\nPreprocessing completed.")
    print("Training matrix:", X_train_processed.shape)
    print("Validation matrix:", X_validation_processed.shape)
    print("Test matrix:", X_test_processed.shape)
    print("All data matrix:", X_processed.shape)

    X_cluster.to_csv(
        OUTPUT_DIR / "clustering_input_features.csv",
        index=False
    )

    # ========================================================
    # 14. COMMON METRIC SAMPLE
    # ========================================================

    COMMON_METRIC_SAMPLE_SIZE = min(
        MAX_METRIC_SAMPLE,
        MAX_AGGLOMERATIVE_SAMPLE
    )

    X_metric, metric_indices = get_metric_sample(
        X_train_processed,
        COMMON_METRIC_SAMPLE_SIZE,
        RANDOM_STATE
    )

    X_agg = X_metric
    agg_indices = metric_indices

    print("\nCommon training metric sample size:", len(X_metric))
    print("All algorithms use the same metric sample.")

    # ========================================================
    # 15. K-MEANS BASELINE
    # ========================================================

    kmeans_training_start = time.perf_counter()
    kmeans_candidate_times = []

    print("\n" + "=" * 70)
    print("K-MEANS BASELINE")
    print("=" * 70)

    baseline_kmeans_start = time.perf_counter()
    baseline_kmeans = KMeans(
        n_clusters=BASELINE_K,
        random_state=RANDOM_STATE,
        n_init=KMEANS_N_INIT_OPTIMIZATION
    )

    baseline_kmeans_labels = baseline_kmeans.fit_predict(
        X_train_processed
    )
    kmeans_baseline_training_seconds = time.perf_counter() - baseline_kmeans_start

    baseline_kmeans_metric_labels = (
        baseline_kmeans_labels[metric_indices]
    )

    baseline_kmeans_metrics = evaluate_clustering(
        X_metric,
        baseline_kmeans_metric_labels
    )

    baseline_kmeans_row = {
        "Algorithm": "KMeans",
        "Configuration": "Baseline",
        "K": BASELINE_K,
        **baseline_kmeans_metrics
    }

    pd.DataFrame([baseline_kmeans_row]).to_csv(
        OUTPUT_DIR / "baseline_kmeans_metrics.csv",
        index=False
    )

    print(pd.DataFrame([baseline_kmeans_row]).to_string(index=False))

    # ========================================================
    # 16. K-MEANS OPTIMIZATION ANALYSIS
    # ========================================================

    print("\n" + "=" * 70)
    print("K-MEANS K ANALYSIS")
    print("=" * 70)

    kmeans_optimization_rows = []

    for k in range(MIN_K, MAX_K + 1):

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=KMEANS_N_INIT_OPTIMIZATION
        )

        candidate_start = time.perf_counter()
        train_labels = model.fit_predict(X_train_processed)
        candidate_seconds = time.perf_counter() - candidate_start
        metric_labels = train_labels[metric_indices]

        metrics = evaluate_clustering(X_metric, metric_labels)

        kmeans_candidate_times.append({"K": int(k), "TrainingTimeSeconds": float(candidate_seconds)})

        kmeans_optimization_rows.append({
            "K": k,
            "TrainingTimeSeconds": float(candidate_seconds),
            "Inertia": float(model.inertia_),
            **metrics
        })

    kmeans_optimization_df = pd.DataFrame(
        kmeans_optimization_rows
    )

    kmeans_optimization_df.to_csv(
        OUTPUT_DIR / "kmeans_optimization_metrics.csv",
        index=False
    )

    print(kmeans_optimization_df.to_string(index=False))

    # Elbow plot
    plt.figure(figsize=(9, 6))

    plt.plot(
        kmeans_optimization_df["K"],
        kmeans_optimization_df["Inertia"],
        marker="o"
    )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia (WCSS)")
    plt.title("K-Means Elbow Method")
    plt.xticks(range(MIN_K, MAX_K + 1))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "kmeans_elbow.png",
        dpi=PLOT_DPI,
        bbox_inches="tight"
    )

    plt.close()

    # Silhouette plot
    plt.figure(figsize=(9, 6))

    plt.plot(
        kmeans_optimization_df["K"],
        kmeans_optimization_df["Silhouette"],
        marker="o"
    )

    plt.axvline(
        FIXED_K,
        color="red",
        linestyle="--",
        label=f"Fixed K = {FIXED_K}"
    )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means Silhouette Score")
    plt.xticks(range(MIN_K, MAX_K + 1))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "kmeans_silhouette.png",
        dpi=PLOT_DPI,
        bbox_inches="tight"
    )

    plt.close()

    # Davies-Bouldin plot
    plt.figure(figsize=(9, 6))

    plt.plot(
        kmeans_optimization_df["K"],
        kmeans_optimization_df["DaviesBouldin"],
        marker="o"
    )

    plt.axvline(
        FIXED_K,
        color="red",
        linestyle="--",
        label=f"Fixed K = {FIXED_K}"
    )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Davies-Bouldin Index")
    plt.title("K-Means Davies-Bouldin Index")
    plt.xticks(range(MIN_K, MAX_K + 1))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "kmeans_davies_bouldin.png",
        dpi=PLOT_DPI,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nFinal K-Means K remains fixed at {FIXED_K}.")

    # ========================================================
    # 17. K-MEANS STABILITY ANALYSIS
    # ========================================================

    print("\n" + "=" * 70)
    print("K-MEANS STABILITY ANALYSIS")
    print("=" * 70)

    stability_rows = []
    kmeans_stability_fit_start = time.perf_counter()

    for k in STABILITY_K_VALUES:

        labels_by_seed = {}

        for seed in RANDOM_SEEDS:

            model = KMeans(
                n_clusters=k,
                random_state=seed,
                n_init=KMEANS_N_INIT_STABILITY
            )

            labels_by_seed[seed] = model.fit_predict(
                X_train_processed
            )

        pairwise_ari = []

        for i in range(len(RANDOM_SEEDS)):

            for j in range(i + 1, len(RANDOM_SEEDS)):

                seed_a = RANDOM_SEEDS[i]
                seed_b = RANDOM_SEEDS[j]

                pairwise_ari.append(
                    adjusted_rand_score(
                        labels_by_seed[seed_a],
                        labels_by_seed[seed_b]
                    )
                )

        stability_rows.append({
            "K": k,
            "MeanARI": float(np.mean(pairwise_ari)),
            "MinARI": float(np.min(pairwise_ari)),
            "MaxARI": float(np.max(pairwise_ari))
        })

    kmeans_stability_fit_seconds = time.perf_counter() - kmeans_stability_fit_start
    stability_df = pd.DataFrame(stability_rows)

    stability_df.to_csv(
        OUTPUT_DIR / "kmeans_stability.csv",
        index=False
    )

    print(stability_df.to_string(index=False))

    # ========================================================
    # 18. FIXED K-MEANS SELECTION REPORT
    # ========================================================

    selection_df = kmeans_optimization_df.merge(
        stability_df,
        on="K",
        how="left"
    )

    selection_df["Stable"] = (
        (selection_df["MeanARI"] >= MIN_ARI_MEAN)
        &
        (selection_df["MinARI"] >= MIN_ARI)
    )

    selection_df["ClusterSizeOK"] = (
        (selection_df["SmallestClusterPercentage"] >= MIN_CLUSTER_PERCENTAGE)
        &
        (selection_df["LargestClusterPercentage"] <= MAX_CLUSTER_PERCENTAGE)
    )

    selection_df = add_composite_ranking(
        selection_df,
        metric_columns=[
            "Silhouette",
            "DaviesBouldin",
            "MeanARI",
            "MinARI",
            "SmallestClusterPercentage",
            "LargestClusterPercentage"
        ]
    )

    selection_df["AnalysisRank"] = (
        selection_df["CompositeScore"].rank(
            method="min",
            ascending=True
        )
    )

    # K=4 is fixed. Ranking cannot override it.
    best_k = FIXED_K

    selection_df["SelectedForFinalClustering"] = (
        selection_df["K"] == FIXED_K
    )

    k_selection_path = OUTPUT_DIR / "kmeans_k_selection.csv"

    selection_df.to_csv(
        k_selection_path,
        index=False
    )

    best_k_row = selection_df[
        selection_df["K"] == FIXED_K
    ].iloc[0]

    print("\nFinal K-Means K:", FIXED_K)
    print("\nMetrics for fixed K:")
    print(best_k_row.to_string())

    fixed_k_justification = pd.DataFrame([{
        "FinalK": FIXED_K,
        "Decision": "Fixed project decision",
        "Reason": (
            "K=4 is predetermined for the final project model. "
            "Other K values are evaluated for diagnostic comparison "
            "and cannot replace the fixed value."
        ),
        "Silhouette": best_k_row["Silhouette"],
        "DaviesBouldin": best_k_row["DaviesBouldin"],
        "MeanARI": best_k_row["MeanARI"],
        "MinARI": best_k_row["MinARI"],
        "SmallestClusterPercentage": (
            best_k_row["SmallestClusterPercentage"]
        ),
        "LargestClusterPercentage": (
            best_k_row["LargestClusterPercentage"]
        ),
        "Stable": best_k_row["Stable"],
        "ClusterSizeOK": best_k_row["ClusterSizeOK"]
    }])

    fixed_k_justification.to_csv(
        OUTPUT_DIR / "fixed_k_justification.csv",
        index=False
    )

    # ========================================================
    # END OF PART 1
    # PART 2 CONTINUES INSIDE run_clustering(CONFIG)
    # ========================================================
        # ========================================================
    kmeans_analysis_training_seconds = time.perf_counter() - kmeans_training_start

    # 19. AGGLOMERATIVE BASELINE
    # ========================================================

    agglomerative_training_start = time.perf_counter()
    agglomerative_candidate_times = []

    print("\n" + "=" * 70)
    print("AGGLOMERATIVE BASELINE")
    print("=" * 70)

    agg_baseline_start = time.perf_counter()
    agg_baseline_model = AgglomerativeClustering(
        n_clusters=BASELINE_K,
        linkage="ward"
    )

    agg_baseline_labels = agg_baseline_model.fit_predict(X_agg)
    agglomerative_baseline_training_seconds = time.perf_counter() - agg_baseline_start

    agg_baseline_row = {
        "Algorithm": "Agglomerative",
        "Configuration": "Baseline",
        "Linkage": "ward",
        "K": BASELINE_K,
        **evaluate_clustering(X_agg, agg_baseline_labels)
    }

    pd.DataFrame([agg_baseline_row]).to_csv(
        OUTPUT_DIR / "baseline_agglomerative_metrics.csv",
        index=False
    )

    print(pd.DataFrame([agg_baseline_row]).to_string(index=False))

    # ========================================================
    # 20. AGGLOMERATIVE OPTIMIZATION
    # ========================================================

    print("\n" + "=" * 70)
    print("AGGLOMERATIVE OPTIMIZATION")
    print("=" * 70)

    agg_optimization_rows = []

    for linkage_method in AGG_LINKAGE_METHODS:

        for k in range(AGG_MIN_K, AGG_MAX_K + 1):

            model = AgglomerativeClustering(
                n_clusters=k,
                linkage=linkage_method
            )

            candidate_start = time.perf_counter()
            raw_labels = model.fit_predict(X_agg)
            labels = balanced_refine_labels(
                X_agg, raw_labels,
                min_percentage=5.0,
                max_percentage=60.0
            )
            candidate_seconds = time.perf_counter() - candidate_start

            agglomerative_candidate_times.append({
                "Linkage": str(linkage_method),
                "K": int(k),
                "TrainingTimeSeconds": float(candidate_seconds)
            })

            row = {
                "Linkage": linkage_method,
                "K": k,
                "TrainingTimeSeconds": float(candidate_seconds),
                **evaluate_clustering(X_agg, labels)
            }

            raw_size_stats = cluster_size_statistics(raw_labels)
            row["RawSmallestClusterPercentage"] = raw_size_stats["SmallestClusterPercentage"]
            row["RawLargestClusterPercentage"] = raw_size_stats["LargestClusterPercentage"]
            row["ClusterSizeOK"] = check_cluster_balance(
                row, 5.0, 60.0
            )

            agg_optimization_rows.append(row)

    agg_optimization_df = pd.DataFrame(agg_optimization_rows)

    agg_optimization_df.to_csv(
        OUTPUT_DIR / "agglomerative_optimization_metrics.csv",
        index=False
    )

    print(agg_optimization_df.to_string(index=False))

    # Strict balanced selection: no progressive threshold relaxation.
    agg_valid = agg_optimization_df[
        np.isfinite(agg_optimization_df["Silhouette"])
        & np.isfinite(agg_optimization_df["DaviesBouldin"])
        & (agg_optimization_df["SmallestClusterPercentage"] >= 5.0)
        & (agg_optimization_df["LargestClusterPercentage"] <= 60.0)
    ].copy()

    agg_relaxation_log = pd.DataFrame([{
        "Stage": 1,
        "MinimumClusterPercentage": 5.0,
        "MaximumClusterPercentage": 60.0,
        "ValidConfigurations": int(len(agg_optimization_df)),
        "EligibleConfigurations": int(len(agg_valid)),
        "SelectedAtThisStage": bool(not agg_valid.empty),
        "Note": "Strict balance criteria; no threshold relaxation"
    }])
    agg_relaxation_log.to_csv(
        OUTPUT_DIR / "agglomerative_relaxation_log.csv",
        index=False
    )

    print("\nAgglomerative strict balance criteria:")
    print("Minimum cluster percentage >= 5.000%")
    print("Maximum cluster percentage <= 60.000%")
    print("Eligible configurations:", len(agg_valid))

    agg_candidates = agg_valid.copy()
    selected_agg_min_percentage = 5.0

    if not agg_candidates.empty:
        agg_candidates["ClusterSizeOKAtSelectedThreshold"] = True
        agg_candidates["SelectedMinimumClusterPercentage"] = 5.0
        agg_candidates = add_composite_ranking(
            agg_candidates,
            metric_columns=[
                "Silhouette",
                "DaviesBouldin",
                "SmallestClusterPercentage",
                "LargestClusterPercentage"
            ]
        )
        agg_candidates = agg_candidates.sort_values(
            "CompositeScore", ascending=True
        )
        best_agg_row = agg_candidates.iloc[0].copy()
        best_agg_k = int(best_agg_row["K"])
        best_agg_linkage = str(best_agg_row["Linkage"])
        agg_selection_status = (
            "Selected using balanced hierarchical clustering refinement "
            "with strict 5%-60% cluster-size constraints"
        )
        best_agg_row["SelectionStatus"] = agg_selection_status
        print("\nSelected Agglomerative K:", best_agg_k)
        print("Selected linkage:", best_agg_linkage)
        print("Selection status:", agg_selection_status)
        print("Minimum cluster percentage:", best_agg_row["SmallestClusterPercentage"])
        print("Maximum cluster percentage:", best_agg_row["LargestClusterPercentage"])
    else:
        best_agg_row = None
        best_agg_k = None
        best_agg_linkage = None
        agg_selection_status = (
            "No configuration satisfied strict 5%-60% balance constraints"
        )
        print("\nNo Agglomerative configuration satisfied the strict balance criteria.")

    agg_candidates.to_csv(
        OUTPUT_DIR / "agglomerative_eligible_configurations.csv",
        index=False
    )

    # AgglomerativeClustering has no native predict() method.
    # Save its selected fitted estimator and centroids for approximate
    # nearest-centroid assignment of future bookings.
    selected_agglomerative_model = None
    agglomerative_centroids = None
    agglomerative_cluster_ids = None
    selected_agglomerative_fit_seconds = 0.0

    if best_agg_k is not None:
        selected_agglomerative_model = AgglomerativeClustering(
            n_clusters=best_agg_k,
            linkage=best_agg_linkage
        )
        selected_agg_fit_start = time.perf_counter()
        selected_agg_raw_labels = (
            selected_agglomerative_model.fit_predict(X_agg)
        )
        selected_agg_labels = balanced_refine_labels(
            X_agg, selected_agg_raw_labels,
            min_percentage=5.0,
            max_percentage=60.0
        )
        selected_agglomerative_fit_seconds = (
            time.perf_counter() - selected_agg_fit_start
        )
        agglomerative_cluster_ids = np.sort(
            np.unique(selected_agg_labels)
        )
        agglomerative_centroids = np.vstack([
            X_agg[selected_agg_labels == cluster_id].mean(axis=0)
            for cluster_id in agglomerative_cluster_ids
        ])
        print(
            "Selected Agglomerative model fitted on the common "
            f"training-only sample ({len(X_agg)} rows)."
        )

    agglomerative_training_seconds = time.perf_counter() - agglomerative_training_start

    # ========================================================
    # 21. GMM BASELINE
    # ========================================================

    gmm_training_start = time.perf_counter()
    gmm_candidate_times = []

    print("\n" + "=" * 70)
    print("GMM BASELINE")
    print("=" * 70)

    gmm_baseline_start = time.perf_counter()
    gmm_baseline = GaussianMixture(
        n_components=GMM_BASELINE_COMPONENTS,
        covariance_type=GMM_BASELINE_COVARIANCE,
        random_state=RANDOM_STATE,
        reg_covar=GMM_REG_COVAR,
        n_init=GMM_N_INIT,
        max_iter=GMM_MAX_ITER
    )

    gmm_baseline.fit(X_train_processed)
    gmm_baseline_training_seconds = time.perf_counter() - gmm_baseline_start

    gmm_baseline_metric_labels = gmm_baseline.predict(X_metric)

    gmm_baseline_metrics = evaluate_clustering(
        X_metric,
        gmm_baseline_metric_labels
    )

    gmm_baseline_row = {
        "Algorithm": "GMM",
        "Configuration": "Baseline",
        "Components": GMM_BASELINE_COMPONENTS,
        "CovarianceType": GMM_BASELINE_COVARIANCE,
        "AIC": float(gmm_baseline.aic(X_metric)),
        "BIC": float(gmm_baseline.bic(X_metric)),
        "Converged": bool(gmm_baseline.converged_),
        **gmm_baseline_metrics
    }

    pd.DataFrame([gmm_baseline_row]).to_csv(
        OUTPUT_DIR / "baseline_gmm_metrics.csv",
        index=False
    )

    print(pd.DataFrame([gmm_baseline_row]).to_string(index=False))

    # ========================================================
    # 22. GMM OPTIMIZATION
    # ========================================================

    print("\n" + "=" * 70)
    print("GMM OPTIMIZATION")
    print("=" * 70)

    gmm_optimization_rows = []
    gmm_models = {}

    for covariance_type in GMM_COVARIANCE_TYPES:

        for components in range(
            GMM_MIN_COMPONENTS,
            GMM_MAX_COMPONENTS + 1
        ):

            model = GaussianMixture(
                n_components=components,
                covariance_type=covariance_type,
                random_state=RANDOM_STATE,
                reg_covar=GMM_REG_COVAR,
                n_init=GMM_N_INIT,
                max_iter=GMM_MAX_ITER
            )

            try:

                candidate_start = time.perf_counter()
                model.fit(X_train_processed)
                candidate_seconds = time.perf_counter() - candidate_start

                metric_labels = model.predict(X_metric)

                metrics = evaluate_clustering(
                    X_metric,
                    metric_labels
                )

                gmm_candidate_times.append({
                    "Components": int(components),
                    "CovarianceType": str(covariance_type),
                    "TrainingTimeSeconds": float(candidate_seconds)
                })

                row = {
                    "Components": components,
                    "TrainingTimeSeconds": float(candidate_seconds),
                    "CovarianceType": covariance_type,
                    "AIC": float(model.aic(X_metric)),
                    "BIC": float(model.bic(X_metric)),
                    "Converged": bool(model.converged_),
                    "Iterations": int(model.n_iter_),
                    **metrics
                }

                row["ClusterSizeOK"] = check_cluster_balance(
                    row,
                    MIN_CLUSTER_PERCENTAGE,
                    MAX_CLUSTER_PERCENTAGE
                )

                gmm_optimization_rows.append(row)

                gmm_models[
                    (components, covariance_type)
                ] = model

            except (
                ValueError,
                np.linalg.LinAlgError
            ) as error:

                print(
                    f"GMM skipped: components={components}, "
                    f"covariance={covariance_type}. "
                    f"Reason: {error}"
                )

    gmm_optimization_df = pd.DataFrame(gmm_optimization_rows)

    if gmm_optimization_df.empty:
        raise ValueError(
            "No valid GMM configuration was found."
        )

    gmm_optimization_df.to_csv(
        OUTPUT_DIR / "gmm_optimization_metrics.csv",
        index=False
    )

    print(gmm_optimization_df.to_string(index=False))

    gmm_eligible = gmm_optimization_df[
        gmm_optimization_df["Converged"]
        & gmm_optimization_df["Silhouette"].notna()
        & gmm_optimization_df["DaviesBouldin"].notna()
        & gmm_optimization_df["BIC"].notna()
        & gmm_optimization_df["ClusterSizeOK"]
    ].copy()

    if not gmm_eligible.empty:

        gmm_eligible = add_composite_ranking(
            gmm_eligible,
            metric_columns=[
                "Silhouette",
                "DaviesBouldin",
                "SmallestClusterPercentage",
                "LargestClusterPercentage",
                "BIC"
            ],
            weights={
                "Silhouette": 1.0,
                "DaviesBouldin": 1.0,
                "SmallestClusterPercentage": 1.0,
                "LargestClusterPercentage": 1.0,
                "BIC": 0.5
            }
        )

        gmm_eligible = gmm_eligible.sort_values(
            "CompositeScore",
            ascending=True
        )

        best_gmm_row = gmm_eligible.iloc[0]

        best_gmm_components = int(best_gmm_row["Components"])
        best_gmm_covariance = str(best_gmm_row["CovarianceType"])

        best_gmm_model = gmm_models[
            (best_gmm_components, best_gmm_covariance)
        ]

        print("\nSelected GMM components:", best_gmm_components)
        print("Selected GMM covariance:", best_gmm_covariance)

    else:

        best_gmm_row = None
        best_gmm_components = None
        best_gmm_covariance = None
        best_gmm_model = None

        print(
            "\nNo GMM configuration satisfied the selection criteria."
        )

    gmm_eligible.to_csv(
        OUTPUT_DIR / "gmm_eligible_configurations.csv",
        index=False
    )

    gmm_training_seconds = time.perf_counter() - gmm_training_start

    # ========================================================
    # 23. AGGLOMERATIVE DENDROGRAM
    # ========================================================

    print("\n" + "=" * 70)
    print("AGGLOMERATIVE DENDROGRAM")
    print("=" * 70)

    if len(X_train_processed) > DENDROGRAM_SAMPLE_SIZE:

        dendrogram_indices = np.random.default_rng(
            RANDOM_STATE
        ).choice(
            len(X_train_processed),
            size=DENDROGRAM_SAMPLE_SIZE,
            replace=False
        )

        X_dendrogram = X_train_processed[dendrogram_indices]

    else:

        X_dendrogram = X_train_processed

    if (
        DENDROGRAM_LINKAGE == "ward"
        and DENDROGRAM_METRIC != "euclidean"
    ):
        raise ValueError(
            "Ward linkage requires Euclidean distance."
        )

    hierarchy_matrix = linkage(
        X_dendrogram,
        method=DENDROGRAM_LINKAGE,
        metric=DENDROGRAM_METRIC
    )

    plt.figure(figsize=(14, 7))

    dendrogram(
        hierarchy_matrix,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90,
        leaf_font_size=9,
        show_contracted=True
    )

    plt.title(
        "Agglomerative Clustering Dendrogram "
        f"({DENDROGRAM_LINKAGE} linkage)"
    )

    plt.xlabel("Merged sample groups")
    plt.ylabel("Distance")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "agglomerative_dendrogram.png",
        dpi=PLOT_DPI,
        bbox_inches="tight"
    )

    plt.close()

    print("Dendrogram saved successfully.")
    print("Dendrogram sample size:", len(X_dendrogram))

    # ========================================================
    # 24. BASELINE VS OPTIMIZED COMPARISON
    # ========================================================

    print("\n" + "=" * 70)
    print("BASELINE VS OPTIMIZED COMPARISON")
    print("=" * 70)

    kmeans_optimized_row = {
        "Algorithm": "KMeans",
        "Configuration": "Optimized - Fixed K",
        "K": FIXED_K,
        "Silhouette": best_k_row["Silhouette"],
        "DaviesBouldin": best_k_row["DaviesBouldin"],
        "SmallestClusterPercentage": (
            best_k_row["SmallestClusterPercentage"]
        ),
        "LargestClusterPercentage": (
            best_k_row["LargestClusterPercentage"]
        ),
        "NumberOfClusters": best_k_row["NumberOfClusters"],
        "MeanARI": best_k_row["MeanARI"],
        "MinARI": best_k_row["MinARI"],
        "Stable": best_k_row["Stable"]
    }

    # Agglomerative
    if best_agg_row is not None:

        agg_optimized_row = {
            "Algorithm": "Agglomerative",
            "Configuration": "Optimized",
            "K": best_agg_k,
            "Linkage": best_agg_linkage,
            "Silhouette": best_agg_row["Silhouette"],
            "DaviesBouldin": best_agg_row["DaviesBouldin"],
            "SmallestClusterPercentage": (
                best_agg_row["SmallestClusterPercentage"]
            ),
            "LargestClusterPercentage": (
                best_agg_row["LargestClusterPercentage"]
            ),
            "NumberOfClusters": best_agg_row["NumberOfClusters"],
            "ClusterSizeOK": best_agg_row["ClusterSizeOK"],
            "SelectionStatus": agg_selection_status
        }

    else:

        agg_optimized_row = {
            "Algorithm": "Agglomerative",
            "Configuration": "No valid configuration",
            "K": np.nan
        }

    # GMM
    if best_gmm_row is not None:

        gmm_optimized_row = {
            "Algorithm": "GMM",
            "Configuration": "Optimized",
            "K": best_gmm_components,
            "CovarianceType": best_gmm_covariance,
            "AIC": best_gmm_row["AIC"],
            "BIC": best_gmm_row["BIC"],
            "Silhouette": best_gmm_row["Silhouette"],
            "DaviesBouldin": best_gmm_row["DaviesBouldin"],
            "SmallestClusterPercentage": (
                best_gmm_row["SmallestClusterPercentage"]
            ),
            "LargestClusterPercentage": (
                best_gmm_row["LargestClusterPercentage"]
            ),
            "NumberOfClusters": best_gmm_row["NumberOfClusters"]
        }

    else:

        gmm_optimized_row = {
            "Algorithm": "GMM",
            "Configuration": "No acceptable configuration",
            "K": np.nan
        }

    baseline_comparison_df = pd.DataFrame([
        baseline_kmeans_row,
        agg_baseline_row,
        gmm_baseline_row
    ])

    optimized_comparison_df = pd.DataFrame([
        kmeans_optimized_row,
        agg_optimized_row,
        gmm_optimized_row
    ])

    baseline_comparison_df.to_csv(
        OUTPUT_DIR / "all_algorithms_baseline_comparison.csv",
        index=False
    )

    optimized_comparison_df.to_csv(
        OUTPUT_DIR / "all_algorithms_optimized_comparison.csv",
        index=False
    )

    all_algorithm_comparison = pd.concat(
        [
            baseline_comparison_df,
            optimized_comparison_df
        ],
        ignore_index=True,
        sort=False
    )

    metrics_path = OUTPUT_DIR / "all_algorithms_comparison.csv"

    all_algorithm_comparison.to_csv(
        metrics_path,
        index=False
    )

    print(all_algorithm_comparison.to_string(index=False))

    # ========================================================
    # 25. FINAL K-MEANS MODEL
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL K-MEANS MODEL")
    print("=" * 70)

    final_kmeans = KMeans(
        n_clusters=FIXED_K,
        random_state=RANDOM_STATE,
        n_init=KMEANS_N_INIT_FINAL
    )

    # Fit only on training data.
    final_kmeans_start = time.perf_counter()
    final_kmeans.fit(X_train_processed)
    final_kmeans_training_seconds = time.perf_counter() - final_kmeans_start

    # ========================================================
    # LOG CLUSTERING EXPERIMENTS
    # ========================================================

    experiment_log_path = Path("outputs") / "experiments.csv"

    def prepare_log_metrics(row, extra_fields=None):
        """Prepare metrics from either a dictionary or a pandas Series."""

        fields = [
            "Silhouette",
            "DaviesBouldin",
            "SmallestClusterPercentage",
            "LargestClusterPercentage",
            "NumberOfClusters"
        ]

        if extra_fields:
            fields.extend(extra_fields)

        # Baseline result rows are dictionaries, while optimized rows are
        # commonly pandas Series. Support both formats.
        available_fields = row.keys() if isinstance(row, dict) else row.index

        metrics = {}

        for field in fields:
            if field not in available_fields:
                continue

            value = row[field]

            if pd.isna(value):
                metrics[field] = None
            elif isinstance(value, (bool, np.bool_)):
                metrics[field] = bool(value)
            elif isinstance(value, (int, np.integer)):
                metrics[field] = int(value)
            elif isinstance(value, (float, np.floating)):
                metrics[field] = float(value)
            else:
                metrics[field] = value

        return metrics

    # KMeans - Baseline
    log_experiment(
        task="clustering",
        model="KMeans",
        stage="baseline",
        metrics=prepare_log_metrics(baseline_kmeans_row),
        time_seconds=kmeans_baseline_training_seconds,
        filepath=experiment_log_path
    )

    # KMeans - Optimized
    log_experiment(
        task="clustering",
        model="KMeans",
        stage="tuned",
        metrics=prepare_log_metrics(best_k_row, ["K", "MeanARI", "MinARI"]),
        time_seconds=final_kmeans_training_seconds,
        filepath=experiment_log_path
    )

    # Agglomerative - Baseline
    log_experiment(
        task="clustering",
        model="Agglomerative",
        stage="baseline",
        metrics=prepare_log_metrics(agg_baseline_row),
        time_seconds=agglomerative_baseline_training_seconds,
        filepath=experiment_log_path
    )

    # Agglomerative - Optimized
    if best_agg_row is not None:
        log_experiment(
            task="clustering",
            model="Agglomerative",
            stage="tuned",
            metrics=prepare_log_metrics(best_agg_row, ["K"]),
            time_seconds=selected_agglomerative_fit_seconds,
            filepath=experiment_log_path
        )

    # GMM - Baseline
    log_experiment(
        task="clustering",
        model="GMM",
        stage="baseline",
        metrics=prepare_log_metrics(
            gmm_baseline_row,
            ["Components", "AIC", "BIC"]
        ),
        time_seconds=gmm_baseline_training_seconds,
        filepath=experiment_log_path
    )

    # GMM - Optimized
    if best_gmm_row is not None:
        log_experiment(
            task="clustering",
            model="GMM",
            stage="tuned",
            metrics=prepare_log_metrics(
                best_gmm_row,
                ["Components", "AIC", "BIC"]
            ),
            time_seconds=float(best_gmm_row["TrainingTimeSeconds"]),
            filepath=experiment_log_path
        )

    print("\nClustering experiments logged successfully.")
    print("Experiment log:", experiment_log_path)


    # Predict all cleaned rows.
    final_labels = final_kmeans.predict(X_processed)

    df["Cluster"] = final_labels
    df["DataSplit"] = "unknown"

    df.loc[train_positions, "DataSplit"] = "train"
    df.loc[validation_positions, "DataSplit"] = "validation"
    df.loc[test_positions, "DataSplit"] = "test"

    print("\nFinal K-Means cluster counts:")
    print(df["Cluster"].value_counts().sort_index())

    print("\nCluster counts by split:")
    print(pd.crosstab(df["DataSplit"], df["Cluster"]))

    df.to_csv(
        OUTPUT_DIR / "hotel_bookings_with_clusters.csv",
        index=False
    )

    # ========================================================
    # 26. CLUSTER PROFILING
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL CLUSTER PROFILING")
    print("=" * 70)

    final_cluster_sizes = save_cluster_profiles(
        df.drop(columns=["Cluster"], errors="ignore"),
        final_labels,
        FIXED_K,
        OUTPUT_DIR,
        numerical_features,
        categorical_features,
        prefix="final"
    )

    print("\nFinal cluster sizes:")
    print(final_cluster_sizes)

    # ========================================================
    # 27. PCA VISUALIZATION
    # ========================================================

    print("\nCreating PCA visualization...")

    if len(X_processed) > MAX_PCA_SAMPLE:

        pca_indices = np.random.default_rng(
            RANDOM_STATE
        ).choice(
            len(X_processed),
            size=MAX_PCA_SAMPLE,
            replace=False
        )

    else:

        pca_indices = np.arange(len(X_processed))

    X_pca_input = X_processed[pca_indices]
    labels_pca = final_labels[pca_indices]

    # Fit PCA on training data only.
    pca = PCA(
        n_components=PCA_COMPONENTS,
        random_state=RANDOM_STATE
    )

    pca.fit(X_train_processed)

    X_pca = pca.transform(X_pca_input)

    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Cluster": labels_pca
    })

    plt.figure(figsize=(10, 7))

    for cluster_id in sorted(pca_df["Cluster"].unique()):

        cluster_points = pca_df[
            pca_df["Cluster"] == cluster_id
        ]

        plt.scatter(
            cluster_points["PC1"],
            cluster_points["PC2"],
            label=f"Cluster {cluster_id}",
            alpha=0.5,
            s=12
        )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.title(
        f"PCA Visualization of K-Means Clusters (K={FIXED_K})"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "final_clusters_pca.png",
        dpi=PLOT_DPI,
        bbox_inches="tight"
    )

    plt.close()

    pca_df.to_csv(
        OUTPUT_DIR / "final_clusters_pca_coordinates.csv",
        index=False
    )

    print(
        "PCA explained variance:",
        round(float(pca.explained_variance_ratio_.sum()), 4)
    )

    # ========================================================
    # 28. FINAL K-MEANS STABILITY TEST
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL K-MEANS STABILITY TEST")
    print("=" * 70)

    final_stability_pairs = []
    labels_by_seed = {}
    final_stability_fit_start = time.perf_counter()

    for seed in RANDOM_SEEDS:

        model = KMeans(
            n_clusters=FIXED_K,
            random_state=seed,
            n_init=KMEANS_N_INIT_STABILITY
        )

        labels_by_seed[seed] = model.fit_predict(
            X_train_processed
        )

    for i in range(len(RANDOM_SEEDS)):

        for j in range(i + 1, len(RANDOM_SEEDS)):

            seed_a = RANDOM_SEEDS[i]
            seed_b = RANDOM_SEEDS[j]

            ari = adjusted_rand_score(
                labels_by_seed[seed_a],
                labels_by_seed[seed_b]
            )

            final_stability_pairs.append({
                "K": FIXED_K,
                "SeedA": seed_a,
                "SeedB": seed_b,
                "ARI": ari
            })

    final_kmeans_stability_fit_seconds = time.perf_counter() - final_stability_fit_start
    final_stability_df = pd.DataFrame(final_stability_pairs)

    final_stability_df.to_csv(
        OUTPUT_DIR / "final_kmeans_stability_pairs.csv",
        index=False
    )

    print(final_stability_df.to_string(index=False))

    # ========================================================
    # 29. SAVE MODEL ARTIFACTS
    # ========================================================

    print("\n" + "=" * 70)
    print("SAVING MODEL ARTIFACTS")
    print("=" * 70)

    joblib.dump(
        preprocessor,
        MODELS_DIR / "preprocessor.joblib"
    )

    joblib.dump(
        final_kmeans,
        MODELS_DIR / "final_kmeans_k4.joblib"
    )

    joblib.dump(
        pca,
        MODELS_DIR / "pca.joblib"
    )

    if best_gmm_model is not None:
        joblib.dump(
            best_gmm_model,
            MODELS_DIR / "selected_gmm.joblib"
        )
        print("Selected GMM model saved.")
    else:
        print(
            "No selected GMM model was available; "
            "GMM artifact was not created."
        )

    if selected_agglomerative_model is not None:
        joblib.dump(
            {
                "model": selected_agglomerative_model,
                "centroids": agglomerative_centroids,
                "cluster_ids": agglomerative_cluster_ids,
                "k": best_agg_k,
                "linkage": best_agg_linkage,
                "training_sample_size": int(len(X_agg)),
                "assignment_method": (
                    "Nearest centroid; approximate because "
                    "AgglomerativeClustering has no predict() method."
                )
            },
            MODELS_DIR / "selected_agglomerative.joblib"
        )
        print("Selected Agglomerative model and centroids saved.")
    else:
        print(
            "No selected Agglomerative model was available; "
            "Agglomerative artifact was not created."
        )

    model_bundle = {
        "preprocessor": preprocessor,
        "final_kmeans": final_kmeans,
        "selected_gmm": best_gmm_model,
        "selected_agglomerative": selected_agglomerative_model,
        "agglomerative_centroids": agglomerative_centroids,
        "agglomerative_cluster_ids": agglomerative_cluster_ids,
        "agglomerative_k": best_agg_k,
        "agglomerative_linkage": best_agg_linkage,
        "agglomerative_assignment_method": (
            "Nearest cluster centroid"
            if agglomerative_centroids is not None
            else None
        ),
        "pca": pca,
        "feature_columns": clustering_features,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "log_features": log_features,
        "feature_engineering": feature_engineering,
        "missing_values": MISSING_VALUES,
        "fixed_k": FIXED_K,
        "random_state": RANDOM_STATE
    }

    joblib.dump(
        model_bundle,
        MODELS_DIR / "clustering_model_bundle.joblib"
    )

    feature_schema = {
        "feature_columns": clustering_features,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "excluded_features": excluded_features,
        "log_transformed_features": log_features,
        "fixed_k": FIXED_K
    }

    with open(
        MODELS_DIR / "feature_schema.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            feature_schema,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Preprocessor saved.")
    print("Final K-Means model saved.")
    print("PCA model saved.")
    print("Model bundle saved.")
    print("Feature schema saved.")

    # ========================================================
    # 30. SAVE FEATURE DECISIONS AND CONFIGURATION
    # ========================================================

    decision_rows = []

    for feature, decision_data in CONFIG["feature_decisions"].items():

        decision_rows.append({
            "Feature": feature,
            "Decision": decision_data["decision"],
            "Reason": decision_data["reason"]
        })

    feature_decisions_df = pd.DataFrame(decision_rows)

    feature_decisions_df.to_csv(
        OUTPUT_DIR / "feature_decisions.csv",
        index=False
    )

    config_summary = {
        "RandomState": RANDOM_STATE,
        "FixedFinalKMeansK": FIXED_K,
        "SelectedKMeansK": best_k,
        "SelectedAgglomerativeK": (
            best_agg_k
            if best_agg_k is not None
            else "None"
        ),
        "SelectedAgglomerativeLinkage": (
            best_agg_linkage
            if best_agg_linkage is not None
            else "None"
        ),
        "AgglomerativeSelectionStatus": agg_selection_status,
        "SelectedGMMComponents": (
            best_gmm_components
            if best_gmm_components is not None
            else "None"
        ),
        "SelectedGMMCovariance": (
            best_gmm_covariance
            if best_gmm_covariance is not None
            else "None"
        ),
        "BaselineK": BASELINE_K,
        "MinK": MIN_K,
        "MaxK": MAX_K,
        "MinimumClusterPercentage": MIN_CLUSTER_PERCENTAGE,
        "MaximumClusterPercentage": MAX_CLUSTER_PERCENTAGE,
        "MetricSample": len(X_metric),
        "PCASample": len(pca_indices),
        "AgglomerativeSample": len(X_agg),
        "DendrogramSample": len(X_dendrogram),
        "TrainingRows": len(train_positions),
        "ValidationRows": len(validation_positions),
        "TestRows": len(test_positions),
        "PreprocessorFit": "Training only",
        "KMeansFit": "Training only",
        "GMMFit": "Training only",
        "AgglomerativeEvaluation": "Common training-only sample",
        "CommonMetricSample": True,
        "KSelectionMethod": "Fixed K = 4",
        "ModelArtifactsSaved": True,
        "InferenceBundleSaved": True
    }

    pd.DataFrame([config_summary]).to_csv(
        OUTPUT_DIR / "clustering_configuration_summary.csv",
        index=False
    )

    # ========================================================
    # 30B. SEARCH SPACE, SELECTION CRITERIA, AND TRAINING TIMES
    # ========================================================

    search_space_and_selection = {
        "KMeans": {
            "search_space": {"K_values": list(range(MIN_K, MAX_K + 1))},
            "selection_criterion": (
                "K=4 is the predefined final project choice. The tested K "
                "values are compared using inertia, Silhouette (higher is "
                "better), Davies-Bouldin (lower is better), cluster-size "
                "distribution, and stability (MeanARI/MinARI). K=4 is "
                "retained as the best overall trade-off, not as the winner "
                "of every individual metric."
            ),
            "selected_configuration": {"K": int(FIXED_K)}
        },
        "Agglomerative": {
            "search_space": {
                "K_values": list(range(AGG_MIN_K, AGG_MAX_K + 1)),
                "linkage_methods": list(AGG_LINKAGE_METHODS)
            },
            "selection_criterion": (
                "Start from AgglomerativeClustering labels, then apply a "
                "capacity-constrained centroid reassignment refinement. "
                "Only candidates with every cluster >= 5% and <= 60% are "
                "eligible. No threshold relaxation is allowed. Among eligible "
                "candidates, use equal-weight composite ranking of Silhouette "
                "(higher is better), Davies-Bouldin (lower is better), and "
                "cluster-size balance."
            ),
            "minimum_cluster_percentage_used": (
                float(selected_agg_min_percentage)
                if selected_agg_min_percentage is not None else None
            ),
            "minimum_cluster_percentage": 5.0,
            "maximum_cluster_percentage": 60.0,
            "refinement": "Capacity-constrained centroid reassignment initialized from hierarchical labels",
            "selected_configuration": (
                {"K": int(best_agg_k), "linkage": best_agg_linkage}
                if best_agg_k is not None else None
            ),
            "selection_status": agg_selection_status
        },
        "GMM": {
            "search_space": {
                "component_values": list(range(GMM_MIN_COMPONENTS, GMM_MAX_COMPONENTS + 1)),
                "covariance_types": list(GMM_COVARIANCE_TYPES)
            },
            "selection_criterion": (
                "Keep converged models with finite Silhouette, "
                "Davies-Bouldin and BIC, and cluster sizes within the "
                "configured minimum/maximum limits. Rank eligible models "
                "using weighted composite ranks: Silhouette, "
                "Davies-Bouldin, smallest/largest cluster percentages "
                "(weight 1 each), and BIC (weight 0.5). Lower composite "
                "score is better."
            ),
            "selected_configuration": (
                {"components": int(best_gmm_components), "covariance_type": best_gmm_covariance}
                if best_gmm_components is not None else None
            )
        }
    }

    with open(OUTPUT_DIR / "search_space_and_selection.json", "w", encoding="utf-8") as file:
        json.dump(search_space_and_selection, file, indent=4, ensure_ascii=False)

    training_times = {
        "KMeans": {
            "baseline_training_seconds": float(kmeans_baseline_training_seconds),
            "baseline_fit_seconds": float(kmeans_baseline_training_seconds),
            "optimization_candidate_fit_seconds": float(sum(x["TrainingTimeSeconds"] for x in kmeans_candidate_times)),
            "stability_fit_seconds": float(kmeans_stability_fit_seconds),
            "final_model_fit_seconds": float(final_kmeans_training_seconds),
            "final_stability_fit_seconds": float(final_kmeans_stability_fit_seconds),
            "total_model_fit_seconds": float(kmeans_baseline_training_seconds + sum(x["TrainingTimeSeconds"] for x in kmeans_candidate_times) + kmeans_stability_fit_seconds + final_kmeans_training_seconds + final_kmeans_stability_fit_seconds),
            "experiment_elapsed_seconds": float(kmeans_analysis_training_seconds + final_kmeans_training_seconds),
            "candidate_training_times": kmeans_candidate_times
        },
        "Agglomerative": {
            "balance_refinement": "minimum 5%, maximum 60%",
            "baseline_fit_seconds": float(agglomerative_baseline_training_seconds),
            "optimization_candidate_fit_seconds": float(sum(x["TrainingTimeSeconds"] for x in agglomerative_candidate_times)),
            "selected_model_fit_seconds": float(selected_agglomerative_fit_seconds),
            "total_model_fit_seconds": float(agglomerative_baseline_training_seconds + sum(x["TrainingTimeSeconds"] for x in agglomerative_candidate_times) + selected_agglomerative_fit_seconds),
            "experiment_elapsed_seconds": float(agglomerative_training_seconds),
            "candidate_training_times": agglomerative_candidate_times
        },
        "GMM": {
            "baseline_fit_seconds": float(gmm_baseline_training_seconds),
            "optimization_candidate_fit_seconds": float(sum(x["TrainingTimeSeconds"] for x in gmm_candidate_times)),
            "total_model_fit_seconds": float(gmm_baseline_training_seconds + sum(x["TrainingTimeSeconds"] for x in gmm_candidate_times)),
            "experiment_elapsed_seconds": float(gmm_training_seconds),
            "candidate_training_times": gmm_candidate_times
        },
        "timing_note": (
            "Measured with time.perf_counter() on this execution environment. "
            "Fit seconds measure estimator fitting only. Experiment elapsed "
            "seconds include the algorithm search and evaluation work. "
            "Times are machine- and system-load-dependent."
        )
    }

    with open(OUTPUT_DIR / "training_times.json", "w", encoding="utf-8") as file:
        json.dump(training_times, file, indent=4, ensure_ascii=False)

    training_time_rows = []
    for algorithm_name, details in training_times.items():
        if algorithm_name == "timing_note":
            continue
        for stage_name, seconds in details.items():
            if isinstance(seconds, (int, float)):
                training_time_rows.append({
                    "Algorithm": algorithm_name,
                    "Stage": stage_name,
                    "TrainingTimeSeconds": float(seconds)
                })
    pd.DataFrame(training_time_rows).to_csv(
        OUTPUT_DIR / "training_times.csv", index=False
    )

    # ========================================================
    # 31. FINAL VALIDATION
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL VALIDATION")
    print("=" * 70)

    assert FIXED_K == 4
    assert MIN_K <= FIXED_K <= MAX_K
    assert best_k == FIXED_K

    assert len(final_labels) == len(df)
    assert df["Cluster"].notna().all()
    assert df["Cluster"].nunique() == FIXED_K

    assert np.isfinite(X_train_processed).all()
    assert np.isfinite(X_validation_processed).all()
    assert np.isfinite(X_test_processed).all()
    assert np.isfinite(X_processed).all()

    assert len(X_train_processed) == len(train_positions)
    assert len(X_validation_processed) == len(validation_positions)
    assert len(X_test_processed) == len(test_positions)

    assert set(df["DataSplit"].unique()) == {
        "train",
        "validation",
        "test"
    }

    assert not kmeans_optimization_df.empty
    assert not agg_optimization_df.empty
    assert not gmm_optimization_df.empty
    assert best_agg_k is not None, (
        "Agglomerative optimization did not produce an eligible configuration."
    )
    assert selected_agg_min_percentage is not None
    assert selected_agg_min_percentage > 0.0
    assert selected_agg_min_percentage == 5.0
    assert best_agg_row["SmallestClusterPercentage"] >= 5.0
    assert best_agg_row["LargestClusterPercentage"] <= 60.0

    assert set(kmeans_optimization_df["K"]) == set(
        range(MIN_K, MAX_K + 1)
    )

    selected_row = selection_df[
        selection_df["K"] == FIXED_K
    ]

    assert len(selected_row) == 1

    assert bool(
        selected_row.iloc[0]["SelectedForFinalClustering"]
    )

    # Verify model artifacts.
    assert (MODELS_DIR / "preprocessor.joblib").exists()
    assert (MODELS_DIR / "final_kmeans_k4.joblib").exists()
    assert (MODELS_DIR / "pca.joblib").exists()
    assert (MODELS_DIR / "clustering_model_bundle.joblib").exists()
    assert (MODELS_DIR / "feature_schema.json").exists()
    assert (OUTPUT_DIR / "training_times.json").exists()
    assert (OUTPUT_DIR / "training_times.csv").exists()
    assert (OUTPUT_DIR / "search_space_and_selection.json").exists()

    if best_gmm_model is not None:
        assert (MODELS_DIR / "selected_gmm.joblib").exists()
    if selected_agglomerative_model is not None:
        assert (MODELS_DIR / "selected_agglomerative.joblib").exists()

    # ========================================================
    # 32. CREATE MANIFEST FOR MEMBER 6
    # ========================================================

    print("\n" + "=" * 70)
    print("CREATING CLUSTERING MANIFEST")
    print("=" * 70)

    summary_path = write_clustering_manifest(
        base_dir=BASE_DIR,
        base_output_dir=BASE_OUTPUT_DIR,
        output_dir=OUTPUT_DIR,
        n_rows_used=len(df),
        selected_features_path=selected_features_path,
        metrics_path=metrics_path,
        k_selection_path=k_selection_path,
        selected_k=FIXED_K,
        min_k=MIN_K,
        max_k=MAX_K,
        models_dir=MODELS_DIR,
        selected_agg_k=best_agg_k,
        selected_agg_linkage=best_agg_linkage,
        agg_selection_status=agg_selection_status
    )

    # Read the manifest again to verify valid JSON.
    with open(
        summary_path,
        "r",
        encoding="utf-8"
    ) as file:

        saved_manifest = json.load(file)

    assert saved_manifest["selected_k"] == FIXED_K
    assert saved_manifest["selected_algorithm"] == "KMeans"
    assert saved_manifest["n_rows_used"] == len(df)
    assert "models" in saved_manifest
    assert saved_manifest["models"]["model_bundle"] is not None

    print("Manifest validation passed.")

    # ========================================================
    # 33. FINAL SUMMARY
    # ========================================================

    print("\nDataset rows:", len(df))
    print("Selected features:", len(clustering_features))

    print("Training rows:", len(X_train_processed))
    print("Validation rows:", len(X_validation_processed))
    print("Test rows:", len(X_test_processed))

    print("Processed matrix shape:", X_processed.shape)

    print("\nFinal K-Means K (FIXED):", FIXED_K)

    print("Selected Agglomerative K:", best_agg_k)
    print("Selected Agglomerative linkage:", best_agg_linkage)
    print("Agglomerative status:", agg_selection_status)

    print("Selected GMM components:", best_gmm_components)
    print("Selected GMM covariance:", best_gmm_covariance)

    print("\nPreprocessor fitted on training data only.")
    print("K-Means and GMM fitted on training data only.")
    print("Agglomerative fitted/evaluated on a training-only sample.")
    print("All algorithms used the same metric sample.")
    print("Validation and test data were not used for model selection.")

    print("\nAll K-Means K values were evaluated for analysis.")
    print(f"Final K-Means model uses fixed K = {FIXED_K}.")

    print("\nTraining times (seconds):")
    print(json.dumps(training_times, indent=2, ensure_ascii=False))

    print("\nSearch space and selection criteria saved in:")
    print(OUTPUT_DIR / "search_space_and_selection.json")

    print("\nModel artifacts saved in:")
    print(MODELS_DIR.resolve())

    print("\nAll output files saved in:")
    print(OUTPUT_DIR.resolve())

    print("\nClustering manifest saved in:")
    print(summary_path.resolve())

    print("\nClustering analysis completed successfully.")

    return {
        "output_dir": OUTPUT_DIR,
        "models_dir": MODELS_DIR,
        "summary_path": summary_path,
        "fixed_k": FIXED_K,
        "training_times_path": OUTPUT_DIR / "training_times.json",
        "search_space_path": OUTPUT_DIR / "search_space_and_selection.json",
        "model_bundle_path": (
            MODELS_DIR / "clustering_model_bundle.joblib"
        )
    }


# ============================================================
# 34. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parents[2]
    CONFIG_FILE = BASE_DIR / "config.yaml"
    CLUSTER_CONFIG_FILE = BASE_DIR / "src" / "clustering" / "clustering_config.yaml"

    for required in (CONFIG_FILE, CLUSTER_CONFIG_FILE):
        if not required.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {required}"
            )

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        CONFIG = yaml.safe_load(file)

    # Clustering's task settings were moved out of the shared config into
    # clustering_config.yaml; merge them in, with the shared config winning.
    with open(CLUSTER_CONFIG_FILE, "r", encoding="utf-8") as file:
        CLUSTER_CONFIG = yaml.safe_load(file) or {}

    MERGED = dict(CLUSTER_CONFIG)
    MERGED.update(CONFIG)

    result = run_clustering(MERGED)

    print("\nClustering run completed.")
    print("Output directory:", result["output_dir"])
    print("Models directory:", result["models_dir"])
    print("Manifest:", result["summary_path"])
    print("Fixed K:", result["fixed_k"])