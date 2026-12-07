
# ============================================================
# HOTEL BOOKING DEMAND - CLUSTERING ANALYSIS
# Member 4 - Milestone 2
# Algorithms: K-Means, Agglomerative, Gaussian Mixture Model
# Final K-Means K is FIXED = 4.
# All analyses are retained. Plots are saved without displaying.
# ============================================================

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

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
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score
)

from src.data.load import load_h2
from src.data.split import load_split

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
CONFIG_FILE = BASE_DIR / "config.yaml"

if not CONFIG_FILE.exists():
    raise FileNotFoundError(
        f"Configuration file not found: {CONFIG_FILE}"
    )

with open(CONFIG_FILE, "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

if not isinstance(CONFIG, dict):
    raise ValueError("Invalid configuration file.")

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


# ============================================================
# 2. CONFIGURATION VARIABLES
# ============================================================

RANDOM_STATE = CONFIG["random"]["random_state"]
RANDOM_SEEDS = CONFIG["random"]["seeds"]

DATA_FILE = BASE_DIR / CONFIG["data"]["path"]
SPLIT_FILE = BASE_DIR / CONFIG["split"]["path"]

OUTPUT_DIR = BASE_DIR / CONFIG["paths"]["output_dir"]
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_METRIC_SAMPLE = CONFIG["analysis"]["max_metric_sample"]
MAX_PCA_SAMPLE = CONFIG["analysis"]["max_pca_sample"]
MAX_AGGLOMERATIVE_SAMPLE = (
    CONFIG["analysis"]["max_agglomerative_sample"]
)

PLOT_DPI = CONFIG["plots"]["dpi"]


# -------------------------
# K-Means configuration
# -------------------------

BASELINE_K = CONFIG["kmeans"]["baseline_k"]

MIN_K = CONFIG["kmeans"]["optimization"]["min_k"]
MAX_K = CONFIG["kmeans"]["optimization"]["max_k"]

# Final K-Means K is fixed.
FIXED_K = 4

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

KMEANS_N_INIT_COMPARISON = (
    CONFIG["kmeans"]["n_init"]["comparison"]
)

# Evaluate stability for every K in the analysis range.
STABILITY_K_VALUES = list(range(MIN_K, MAX_K + 1))


# -------------------------
# Agglomerative configuration
# -------------------------

AGG_LINKAGE_METHODS = (
    CONFIG["analysis"]["agglomerative"]["linkage_methods"]
)

AGG_MIN_K = CONFIG["analysis"]["agglomerative"]["min_k"]
AGG_MAX_K = CONFIG["analysis"]["agglomerative"]["max_k"]


# -------------------------
# GMM configuration
# -------------------------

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


# -------------------------
# Dendrogram configuration
# -------------------------

DENDROGRAM_SAMPLE_SIZE = CONFIG["dendrogram"]["sample_size"]
DENDROGRAM_LINKAGE = CONFIG["dendrogram"]["linkage_method"]
DENDROGRAM_METRIC = CONFIG["dendrogram"]["metric"]


# -------------------------
# Cleaning configuration
# -------------------------

GUEST_COLUMNS = CONFIG["cleaning"]["guest_columns"]
ADR_MIN = CONFIG["cleaning"]["adr_min"]
ADR_MAX = CONFIG["cleaning"]["adr_max"]
MISSING_VALUES = CONFIG["cleaning"]["missing_values"]


# -------------------------
# Outlier configuration
# -------------------------

IQR_MULTIPLIER = CONFIG["outliers"]["iqr_multiplier"]
LOG_SKEWNESS_THRESHOLD = (
    CONFIG["outliers"]["log_skewness_threshold"]
)
LOG_CANDIDATES = CONFIG["outliers"]["log_candidates"]

PCA_COMPONENTS = CONFIG["analysis"]["pca"]["components"]


# -------------------------
# Configuration validation
# -------------------------

if not (MIN_K <= BASELINE_K <= MAX_K):
    raise ValueError(
        "Baseline K must be within the K-Means analysis range."
    )

if MIN_K < 2:
    raise ValueError("Minimum K must be at least 2.")

if MIN_K > MAX_K:
    raise ValueError("Invalid K-Means analysis range.")

if not (MIN_K <= FIXED_K <= MAX_K):
    raise ValueError(
        f"Fixed K={FIXED_K} must be within the "
        f"K-Means analysis range ({MIN_K}-{MAX_K})."
    )

if AGG_MIN_K > AGG_MAX_K:
    raise ValueError("Invalid Agglomerative K range.")

if GMM_MIN_COMPONENTS > GMM_MAX_COMPONENTS:
    raise ValueError("Invalid GMM component range.")

if MIN_CLUSTER_PERCENTAGE < 0:
    raise ValueError("Minimum cluster percentage cannot be negative.")

if MAX_CLUSTER_PERCENTAGE > 100:
    raise ValueError("Maximum cluster percentage cannot exceed 100.")

if MIN_CLUSTER_PERCENTAGE >= MAX_CLUSTER_PERCENTAGE:
    raise ValueError("Invalid cluster balance thresholds.")

best_k = FIXED_K

print("Configuration variables loaded.")
print(f"Final K-Means K is fixed at: {FIXED_K}")
print("K-Means analysis range:", f"{MIN_K} to {MAX_K}")


# ============================================================
# 3. LOAD DATA AND SHARED SPLIT
# ============================================================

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
        "Shared split size does not match the original dataset."
    )

print("\nShared split loaded successfully.")
print("Original rows:", SPLIT.n_rows)
print("Training rows:", len(SPLIT.train_idx))
print("Validation rows:", len(SPLIT.validation_idx))
print("Test rows:", len(SPLIT.test_idx))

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


# ============================================================
# 4. DATA CLEANING
# ============================================================

df.columns = df.columns.str.strip()

for col in df.select_dtypes(
    include=["object", "string"]
).columns:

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


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

feature_engineering = CONFIG["feature_engineering"]


# TotalStay
if feature_engineering["total_stay"]["enabled"]:

    stay_columns = (
        feature_engineering["total_stay"]["columns"]
    )

    if all(col in df.columns for col in stay_columns):

        df["TotalStay"] = (
            pd.to_numeric(
                df[stay_columns[0]],
                errors="coerce"
            )
            +
            pd.to_numeric(
                df[stay_columns[1]],
                errors="coerce"
            )
        )


# TotalGuests
if feature_engineering["total_guests"]["enabled"]:

    total_guest_columns = (
        feature_engineering["total_guests"]["columns"]
    )

    if all(col in df.columns for col in total_guest_columns):

        df["TotalGuests"] = (
            df["Adults"].fillna(0)
            + df["Children"].fillna(0)
            + df["Babies"].fillna(0)
        )


# HasCompany
if feature_engineering["has_company"]["enabled"]:

    source_column = (
        feature_engineering["has_company"]["source_column"]
    )

    if source_column in df.columns:
        df["HasCompany"] = (
            df[source_column].notna().astype(int)
        )


# HasAgent
if feature_engineering["has_agent"]["enabled"]:

    source_column = (
        feature_engineering["has_agent"]["source_column"]
    )

    if source_column in df.columns:
        df["HasAgent"] = (
            df[source_column].notna().astype(int)
        )


# HasSpecialRequests
if feature_engineering["has_special_requests"]["enabled"]:

    source_column = (
        feature_engineering["has_special_requests"]["source_column"]
    )

    if source_column in df.columns:

        special_requests = pd.to_numeric(
            df[source_column],
            errors="coerce"
        ).fillna(0)

        df["HasSpecialRequests"] = (
            special_requests > 0
        ).astype(int)

print("\nFeature engineering completed.")


# ============================================================
# 6. SELECT CLUSTERING FEATURES
# ============================================================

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

clustering_features = (
    numerical_features + categorical_features
)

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

pd.DataFrame({
    "Feature": clustering_features,
    "Type": [
        "Numerical" if col in numerical_features
        else "Categorical"
        for col in clustering_features
    ]
}).to_csv(
    OUTPUT_DIR / "selected_clustering_features.csv",
    index=False
)

X_cluster = df[clustering_features].copy()


# ============================================================
# 7. MAP SHARED SPLIT TO CLEANED DATA
# ============================================================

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
        "One of the data splits is empty after cleaning."
    )

print("\nShared split after cleaning:")
print("Training rows:", len(train_positions))
print("Validation rows:", len(validation_positions))
print("Test rows:", len(test_positions))

X_train = X_cluster.iloc[train_positions].copy()
X_validation = X_cluster.iloc[validation_positions].copy()
X_test = X_cluster.iloc[test_positions].copy()


# ============================================================
# 8. SKEWNESS AND OUTLIER ANALYSIS
# ============================================================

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


# ============================================================
# 9. NUMERICAL DISTRIBUTION PLOTS
# ============================================================

if numerical_features:

    n_cols = 3
    n_rows = int(
        np.ceil(len(numerical_features) / n_cols)
    )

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

        axes[i].set_title(
            f"Distribution of {col}"
        )

        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Frequency")

    for i in range(
        len(numerical_features),
        len(axes)
    ):
        axes[i].axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "clustering_numeric_distributions.png",
        dpi=PLOT_DPI,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 10. PREPROCESSING
# ============================================================

# Select log-transformed features using TRAINING data only.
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
        SimpleImputer(
            strategy=numeric_imputation_strategy
        )
    ),
    (
        "scaler",
        StandardScaler()
    )
])

log_numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy=numeric_imputation_strategy
        )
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


# Fit on TRAINING only.
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test without fitting.
X_validation_processed = preprocessor.transform(
    X_validation
)

X_test_processed = preprocessor.transform(
    X_test
)

# Transform all cleaned rows for final assignments.
X_processed = preprocessor.transform(X_cluster)


def to_dense_array(data):
    if hasattr(data, "toarray"):
        data = data.toarray()

    return np.asarray(data, dtype=float)


X_train_processed = to_dense_array(X_train_processed)

X_validation_processed = to_dense_array(
    X_validation_processed
)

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


# ============================================================
# 11. METRIC HELPER FUNCTIONS
# ============================================================

def get_metric_sample(X, max_sample):
    """
    Create a reproducible training-only sample
    for evaluating all clustering algorithms.
    """

    if len(X) <= max_sample:
        return X, np.arange(len(X))

    rng = np.random.default_rng(RANDOM_STATE)

    indices = rng.choice(
        len(X),
        size=max_sample,
        replace=False
    )

    return X[indices], indices


def evaluate_clustering(X, labels):
    """
    Calculate Silhouette and Davies-Bouldin scores.
    """

    labels = np.asarray(labels)
    unique_labels = np.unique(labels)

    if (
        len(unique_labels) < 2
        or len(unique_labels) >= len(labels)
    ):
        return {
            "Silhouette": np.nan,
            "DaviesBouldin": np.nan
        }

    return {
        "Silhouette": float(
            silhouette_score(X, labels)
        ),
        "DaviesBouldin": float(
            davies_bouldin_score(X, labels)
        )
    }


def cluster_size_statistics(labels):
    """
    Calculate cluster-size statistics.
    """

    percentages = (
        pd.Series(labels)
        .value_counts(normalize=True)
        * 100
    )

    return {
        "SmallestClusterPercentage": float(
            percentages.min()
        ),
        "LargestClusterPercentage": float(
            percentages.max()
        ),
        "NumberOfClusters": int(
            percentages.size
        )
    }


def add_composite_ranking(
    data,
    metric_columns,
    weights=None
):
    """
    Rank candidate configurations using several metrics.
    Lower total score means a better ranked configuration.
    """

    result = data.copy()

    if weights is None:
        weights = {
            column: 1.0
            for column in metric_columns
        }

    total_score = pd.Series(
        0.0,
        index=result.index
    )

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
        result["CompositeScore"] = (
            total_score / total_weight
        )

    return result


# Use one common training-only sample for all algorithms.
COMMON_METRIC_SAMPLE_SIZE = min(
    MAX_METRIC_SAMPLE,
    MAX_AGGLOMERATIVE_SAMPLE
)

X_metric, metric_indices = get_metric_sample(
    X_train_processed,
    COMMON_METRIC_SAMPLE_SIZE
)

X_agg = X_metric
agg_indices = metric_indices

print("\nCommon training metric sample size:", len(X_metric))
print("All algorithms will use the same metric sample.")


# ============================================================
# 12. K-MEANS: BASELINE
# ============================================================

print("\n" + "=" * 70)
print("K-MEANS BASELINE")
print("=" * 70)

baseline_kmeans = KMeans(
    n_clusters=BASELINE_K,
    random_state=RANDOM_STATE,
    n_init=KMEANS_N_INIT_OPTIMIZATION
)

baseline_kmeans_labels = baseline_kmeans.fit_predict(
    X_train_processed
)

baseline_kmeans_metric_labels = (
    baseline_kmeans_labels[metric_indices]
)

baseline_kmeans_metrics = evaluate_clustering(
    X_metric,
    baseline_kmeans_metric_labels
)

baseline_kmeans_sizes = cluster_size_statistics(
    baseline_kmeans_metric_labels
)

baseline_kmeans_row = {
    "Algorithm": "KMeans",
    "Configuration": "Baseline",
    "K": BASELINE_K,
    **baseline_kmeans_metrics,
    **baseline_kmeans_sizes
}

print(
    pd.DataFrame([baseline_kmeans_row]).to_string(
        index=False
    )
)

pd.DataFrame([baseline_kmeans_row]).to_csv(
    OUTPUT_DIR / "baseline_kmeans_metrics.csv",
    index=False
)


# ============================================================
# 13. K-MEANS: K ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("K-MEANS K ANALYSIS")
print("=" * 70)

kmeans_optimization_rows = []
kmeans_models = {}
kmeans_labels = {}

# Evaluate every K in the configured range.
# The final K-Means model will always use FIXED_K = 4.

for k in range(MIN_K, MAX_K + 1):

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=KMEANS_N_INIT_OPTIMIZATION
    )

    train_labels = model.fit_predict(
        X_train_processed
    )

    metric_labels = train_labels[metric_indices]

    metrics = evaluate_clustering(
        X_metric,
        metric_labels
    )

    size_stats = cluster_size_statistics(
        metric_labels
    )

    kmeans_optimization_rows.append({
        "K": k,
        "Inertia": float(model.inertia_),
        **metrics,
        **size_stats
    })

    kmeans_models[k] = model
    kmeans_labels[k] = train_labels


kmeans_optimization_df = pd.DataFrame(
    kmeans_optimization_rows
)

print(
    kmeans_optimization_df.to_string(index=False)
)

kmeans_optimization_df.to_csv(
    OUTPUT_DIR / "kmeans_optimization_metrics.csv",
    index=False
)


# -------------------------
# Save Elbow plot without displaying it
# -------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    kmeans_optimization_df["K"],
    kmeans_optimization_df["Inertia"],
    marker="o",
    linewidth=2,
    markersize=7
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia (WCSS)")
plt.title("K-Means Elbow Method")

plt.xticks(
    range(MIN_K, MAX_K + 1)
)

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "kmeans_elbow.png",
    dpi=PLOT_DPI,
    bbox_inches="tight"
)

plt.close()


# -------------------------
# Save Silhouette plot without displaying it
# -------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    kmeans_optimization_df["K"],
    kmeans_optimization_df["Silhouette"],
    marker="o",
    linewidth=2,
    markersize=7
)

plt.axvline(
    FIXED_K,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=f"Fixed K = {FIXED_K}"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("K-Means Silhouette Score")

plt.xticks(
    range(MIN_K, MAX_K + 1)
)

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "kmeans_silhouette.png",
    dpi=PLOT_DPI,
    bbox_inches="tight"
)

plt.close()


# -------------------------
# Save Davies-Bouldin plot without displaying it
# -------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    kmeans_optimization_df["K"],
    kmeans_optimization_df["DaviesBouldin"],
    marker="o",
    linewidth=2,
    markersize=7
)

plt.axvline(
    FIXED_K,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=f"Fixed K = {FIXED_K}"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Davies-Bouldin Index")
plt.title("K-Means Davies-Bouldin Index")

plt.xticks(
    range(MIN_K, MAX_K + 1)
)

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "kmeans_davies_bouldin.png",
    dpi=PLOT_DPI,
    bbox_inches="tight"
)

plt.close()

print(f"\nFinal K-Means K is fixed at {FIXED_K}.")
print("K-Means analysis for all configured K values completed.")
print("K-Means analysis plots saved without displaying.")


# ============================================================
# 14. K-MEANS STABILITY ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("K-MEANS STABILITY ANALYSIS")
print("=" * 70)

stability_rows = []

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


stability_df = pd.DataFrame(stability_rows)

print(stability_df.to_string(index=False))

stability_df.to_csv(
    OUTPUT_DIR / "kmeans_stability.csv",
    index=False
)


# ============================================================
# 15. FINAL K-MEANS K ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("FINAL K-MEANS K ANALYSIS")
print("=" * 70)

# Merge the analysis metrics and stability results.
selection_df = kmeans_optimization_df.merge(
    stability_df,
    on="K",
    how="left"
)

# Diagnostic flags for each K.
selection_df["Stable"] = (
    (selection_df["MeanARI"] >= MIN_ARI_MEAN)
    &
    (selection_df["MinARI"] >= MIN_ARI)
)

selection_df["ClusterSizeOK"] = (
    (
        selection_df["SmallestClusterPercentage"]
        >= MIN_CLUSTER_PERCENTAGE
    )
    &
    (
        selection_df["LargestClusterPercentage"]
        <= MAX_CLUSTER_PERCENTAGE
    )
)

# Calculate a ranking for analysis purposes.
# The ranking is retained for comparison.
# It does NOT change the fixed final K.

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
    selection_df["CompositeScore"]
    .rank(method="min", ascending=True)
)

# Final K-Means K is fixed at 4.
best_k = FIXED_K

selection_df["SelectedForFinalClustering"] = (
    selection_df["K"] == FIXED_K
)

selection_df.to_csv(
    OUTPUT_DIR / "kmeans_k_selection.csv",
    index=False
)

best_k_row = selection_df[
    selection_df["K"] == FIXED_K
].iloc[0]

print(f"\nFinal K-Means K (fixed): {best_k}")

print("\nAnalysis results for the fixed K:")

print(
    "Silhouette:",
    round(float(best_k_row["Silhouette"]), 4)
)

print(
    "Davies-Bouldin:",
    round(float(best_k_row["DaviesBouldin"]), 4)
)

print(
    "Mean ARI:",
    round(float(best_k_row["MeanARI"]), 4)
)

print(
    "Minimum ARI:",
    round(float(best_k_row["MinARI"]), 4)
)

print(
    "Smallest cluster:",
    round(
        float(best_k_row["SmallestClusterPercentage"]),
        3
    ),
    "%"
)

print(
    "Largest cluster:",
    round(
        float(best_k_row["LargestClusterPercentage"]),
        3
    ),
    "%"
)

print("Stability requirement satisfied:", bool(best_k_row["Stable"]))

print(
    "Cluster-size requirement satisfied:",
    bool(best_k_row["ClusterSizeOK"])
)

print(
    f"\nNote: K={FIXED_K} is fixed for the final K-Means model. "
    "All K analysis and stability results are retained for comparison."
)


# ============================================================
# 16. AGGLOMERATIVE: BASELINE
# ============================================================

print("\n" + "=" * 70)
print("AGGLOMERATIVE BASELINE")
print("=" * 70)

agg_baseline_model = AgglomerativeClustering(
    n_clusters=BASELINE_K,
    linkage="ward"
)

agg_baseline_labels = agg_baseline_model.fit_predict(
    X_agg
)

agg_baseline_row = {
    "Algorithm": "Agglomerative",
    "Configuration": "Baseline",
    "Linkage": "ward",
    "K": BASELINE_K,
    **evaluate_clustering(
        X_agg,
        agg_baseline_labels
    ),
    **cluster_size_statistics(
        agg_baseline_labels
    )
}

print(
    pd.DataFrame([agg_baseline_row]).to_string(
        index=False
    )
)

pd.DataFrame([agg_baseline_row]).to_csv(
    OUTPUT_DIR / "baseline_agglomerative_metrics.csv",
    index=False
)


# ============================================================
# 17. AGGLOMERATIVE: OPTIMIZATION
# ============================================================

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

        labels = model.fit_predict(X_agg)

        agg_optimization_rows.append({
            "Linkage": linkage_method,
            "K": k,
            **evaluate_clustering(X_agg, labels),
            **cluster_size_statistics(labels)
        })


agg_optimization_df = pd.DataFrame(
    agg_optimization_rows
)

print(
    agg_optimization_df.to_string(index=False)
)

agg_optimization_df.to_csv(
    OUTPUT_DIR / "agglomerative_optimization_metrics.csv",
    index=False
)


agg_eligible = agg_optimization_df[
    agg_optimization_df["Silhouette"].notna()
    & agg_optimization_df["DaviesBouldin"].notna()
    & (
        agg_optimization_df["SmallestClusterPercentage"]
        >= MIN_CLUSTER_PERCENTAGE
    )
    & (
        agg_optimization_df["LargestClusterPercentage"]
        <= MAX_CLUSTER_PERCENTAGE
    )
].copy()


if not agg_eligible.empty:

    agg_eligible = add_composite_ranking(
        agg_eligible,
        metric_columns=[
            "Silhouette",
            "DaviesBouldin",
            "SmallestClusterPercentage",
            "LargestClusterPercentage"
        ]
    )

    agg_eligible = agg_eligible.sort_values(
        "CompositeScore",
        ascending=True
    )

    best_agg_row = agg_eligible.iloc[0]

    best_agg_k = int(best_agg_row["K"])
    best_agg_linkage = str(best_agg_row["Linkage"])

    print("\nSelected Agglomerative K:", best_agg_k)
    print("Selected Agglomerative linkage:", best_agg_linkage)

else:

    best_agg_row = None
    best_agg_k = None
    best_agg_linkage = None

    print(
        "\nNo acceptable Agglomerative configuration "
        "was found under the cluster-balance criteria."
    )


# ============================================================
# 18. GMM: BASELINE
# ============================================================

print("\n" + "=" * 70)
print("GAUSSIAN MIXTURE MODEL - BASELINE")
print("=" * 70)

gmm_baseline = GaussianMixture(
    n_components=GMM_BASELINE_COMPONENTS,
    covariance_type=GMM_BASELINE_COVARIANCE,
    random_state=RANDOM_STATE,
    reg_covar=GMM_REG_COVAR,
    n_init=GMM_N_INIT,
    max_iter=GMM_MAX_ITER
)

gmm_baseline.fit(X_train_processed)

gmm_baseline_metric_labels = gmm_baseline.predict(
    X_metric
)

gmm_baseline_metrics = evaluate_clustering(
    X_metric,
    gmm_baseline_metric_labels
)

gmm_baseline_sizes = cluster_size_statistics(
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
    **gmm_baseline_metrics,
    **gmm_baseline_sizes
}

print(
    pd.DataFrame([gmm_baseline_row]).to_string(
        index=False
    )
)

pd.DataFrame([gmm_baseline_row]).to_csv(
    OUTPUT_DIR / "baseline_gmm_metrics.csv",
    index=False
)


# ============================================================
# 19. GMM: OPTIMIZATION
# ============================================================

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

            model.fit(X_train_processed)

            metric_labels = model.predict(X_metric)

            metrics = evaluate_clustering(
                X_metric,
                metric_labels
            )

            size_stats = cluster_size_statistics(
                metric_labels
            )

            row = {
                "Components": components,
                "CovarianceType": covariance_type,
                "AIC": float(model.aic(X_metric)),
                "BIC": float(model.bic(X_metric)),
                "Converged": bool(model.converged_),
                "Iterations": int(model.n_iter_),
                **metrics,
                **size_stats
            }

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


gmm_optimization_df = pd.DataFrame(
    gmm_optimization_rows
)

if gmm_optimization_df.empty:
    raise ValueError(
        "No valid GMM configuration was found."
    )

print(
    gmm_optimization_df.to_string(index=False)
)

gmm_optimization_df.to_csv(
    OUTPUT_DIR / "gmm_optimization_metrics.csv",
    index=False
)


gmm_eligible = gmm_optimization_df[
    gmm_optimization_df["Converged"]
    & gmm_optimization_df["Silhouette"].notna()
    & gmm_optimization_df["DaviesBouldin"].notna()
    & gmm_optimization_df["BIC"].notna()
    & (
        gmm_optimization_df["SmallestClusterPercentage"]
        >= MIN_CLUSTER_PERCENTAGE
    )
    & (
        gmm_optimization_df["LargestClusterPercentage"]
        <= MAX_CLUSTER_PERCENTAGE
    )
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

    best_gmm_components = int(
        best_gmm_row["Components"]
    )

    best_gmm_covariance = str(
        best_gmm_row["CovarianceType"]
    )

    best_gmm_model = gmm_models[
        (
            best_gmm_components,
            best_gmm_covariance
        )
    ]

    print(
        "\nSelected GMM components:",
        best_gmm_components
    )

    print(
        "Selected GMM covariance:",
        best_gmm_covariance
    )

    print(
        "Selected GMM BIC:",
        best_gmm_row["BIC"]
    )

    print(
        "GMM selection used multiple metrics; "
        "BIC was a secondary criterion."
    )

else:

    best_gmm_row = None
    best_gmm_components = None
    best_gmm_covariance = None
    best_gmm_model = None

    print(
        "\nNo GMM configuration satisfied all "
        "cluster-balance and convergence criteria."
    )


# ============================================================
# 20. DENDROGRAM
# ============================================================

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

    X_dendrogram = X_train_processed[
        dendrogram_indices
    ]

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


# ============================================================
# 21. BASELINE VS OPTIMIZED COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("BASELINE VS OPTIMIZED COMPARISON")
print("=" * 70)


# K-Means optimized metrics use the fixed K = 4.
kmeans_optimized_row = {
    "Algorithm": "KMeans",
    "Configuration": "Optimized - Fixed K",
    "K": best_k,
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


# Agglomerative optimized metrics.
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
        "NumberOfClusters": best_agg_row["NumberOfClusters"]
    }

else:

    agg_optimized_row = {
        "Algorithm": "Agglomerative",
        "Configuration": "No acceptable configuration",
        "K": np.nan,
        "Linkage": None,
        "Silhouette": np.nan,
        "DaviesBouldin": np.nan,
        "SmallestClusterPercentage": np.nan,
        "LargestClusterPercentage": np.nan,
        "NumberOfClusters": np.nan
    }


# GMM optimized metrics.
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
        "K": np.nan,
        "CovarianceType": None,
        "AIC": np.nan,
        "BIC": np.nan,
        "Silhouette": np.nan,
        "DaviesBouldin": np.nan,
        "SmallestClusterPercentage": np.nan,
        "LargestClusterPercentage": np.nan,
        "NumberOfClusters": np.nan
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

print(
    all_algorithm_comparison.to_string(index=False)
)

all_algorithm_comparison.to_csv(
    OUTPUT_DIR / "all_algorithms_comparison.csv",
    index=False
)


# ============================================================
# 22. FINAL K-MEANS MODEL AND CLUSTER ASSIGNMENTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL K-MEANS MODEL")
print("=" * 70)

# The final model always uses the fixed K = 4.
final_kmeans = KMeans(
    n_clusters=FIXED_K,
    random_state=RANDOM_STATE,
    n_init=KMEANS_N_INIT_FINAL
)

# Fit on training data only.
final_kmeans.fit(X_train_processed)

# Predict clusters for all cleaned rows.
final_labels = final_kmeans.predict(
    X_processed
)

df["Cluster"] = final_labels

df["DataSplit"] = "unknown"

df.loc[train_positions, "DataSplit"] = "train"
df.loc[validation_positions, "DataSplit"] = "validation"
df.loc[test_positions, "DataSplit"] = "test"

print("\nFinal K-Means cluster counts:")

print(
    df["Cluster"]
    .value_counts()
    .sort_index()
)

print("\nCluster counts by split:")

print(
    pd.crosstab(
        df["DataSplit"],
        df["Cluster"]
    )
)

df.to_csv(
    OUTPUT_DIR / "hotel_bookings_with_clusters.csv",
    index=False
)


# ============================================================
# 23. CLUSTER PROFILING AND INTERPRETATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL CLUSTER PROFILING")
print("=" * 70)


def save_cluster_profiles(
    data,
    labels,
    k,
    prefix="final"
):
    """
    Save cluster sizes, numeric summaries,
    categorical modes and cluster assignments.
    """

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
        OUTPUT_DIR / f"{prefix}_cluster_sizes_k{k}.csv",
        index=False
    )

    # Numeric summaries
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
            OUTPUT_DIR / f"{prefix}_numeric_medians_k{k}.csv"
        )

        numeric_means.to_csv(
            OUTPUT_DIR / f"{prefix}_numeric_means_k{k}.csv"
        )

        print("\nNumerical medians:")
        print(numeric_medians)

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

    categorical_profile = pd.DataFrame(
        categorical_rows
    )

    categorical_profile.to_csv(
        OUTPUT_DIR / f"{prefix}_categorical_modes_k{k}.csv",
        index=False
    )

    print("\nCategorical modes:")
    print(categorical_profile)

    # Cluster assignments
    assignments = pd.DataFrame({
        "RowIndex": data["OriginalRowIndex"].to_numpy(),
        "Cluster": np.asarray(labels),
        "DataSplit": data["DataSplit"].to_numpy()
    })

    assignments.to_csv(
        OUTPUT_DIR / f"{prefix}_assignments_k{k}.csv",
        index=False
    )

    return cluster_sizes


final_cluster_sizes = save_cluster_profiles(
    df.drop(
        columns=["Cluster"],
        errors="ignore"
    ),
    final_labels,
    FIXED_K,
    prefix="final"
)


# ============================================================
# 24. PCA VISUALIZATION
# ============================================================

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

for cluster_id in sorted(
    pca_df["Cluster"].unique()
):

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
    "PCA explained variance (PC1 + PC2):",
    round(
        float(pca.explained_variance_ratio_.sum()),
        4
    )
)


# ============================================================
# 25. FINAL K-MEANS STABILITY TEST
# ============================================================

print("\n" + "=" * 70)
print("FINAL K-MEANS STABILITY TEST")
print("=" * 70)

final_stability_pairs = []
labels_by_seed = {}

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


final_stability_df = pd.DataFrame(
    final_stability_pairs
)

final_stability_df.to_csv(
    OUTPUT_DIR / "final_kmeans_stability_pairs.csv",
    index=False
)

print(
    final_stability_df.to_string(index=False)
)


# ============================================================
# 26. SAVE CONFIGURATION AND FEATURE DECISIONS
# ============================================================

print("\nSaving configuration documentation...")

decision_rows = []

for feature, decision_data in CONFIG[
    "feature_decisions"
].items():

    decision_rows.append({
        "Feature": feature,
        "Decision": decision_data["decision"],
        "Reason": decision_data["reason"]
    })

feature_decisions_df = pd.DataFrame(
    decision_rows
)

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
        else "No acceptable configuration"
    ),

    "SelectedAgglomerativeLinkage": (
        best_agg_linkage
        if best_agg_linkage is not None
        else "None"
    ),

    "SelectedGMMComponents": (
        best_gmm_components
        if best_gmm_components is not None
        else "No acceptable configuration"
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

    "KSelectionMethod": "Fixed K = 4"
}

pd.DataFrame([config_summary]).to_csv(
    OUTPUT_DIR / "clustering_configuration_summary.csv",
    index=False
)


# ============================================================
# 27. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)


# Check that the fixed K is within the configured range.
assert MIN_K <= FIXED_K <= MAX_K, (
    "Fixed K is outside the configured K range."
)

assert FIXED_K == 4, (
    "Final K-Means K must remain fixed at 4."
)

assert best_k == FIXED_K, (
    "Fixed K and final K do not match."
)


# Check cluster labels.
assert len(final_labels) == len(df), (
    "Number of cluster labels does not match dataset rows."
)

assert df["Cluster"].notna().all(), (
    "Some rows do not have a cluster assignment."
)

assert df["Cluster"].nunique() == FIXED_K, (
    "Final K-Means cluster count does not match fixed K."
)


# Check processed matrices.
assert np.isfinite(X_train_processed).all()
assert np.isfinite(X_validation_processed).all()
assert np.isfinite(X_test_processed).all()
assert np.isfinite(X_processed).all()


# Check split sizes.
assert len(X_train_processed) == len(train_positions)

assert len(X_validation_processed) == len(
    validation_positions
)

assert len(X_test_processed) == len(test_positions)

assert len(final_labels) == len(df)


# Check split labels.
assert set(
    df["DataSplit"].unique()
) == {
    "train",
    "validation",
    "test"
}


# Check algorithm analysis results.
assert not kmeans_optimization_df.empty
assert not agg_optimization_df.empty
assert not gmm_optimization_df.empty

# Check that all K values were included in the analysis.
assert set(
    kmeans_optimization_df["K"]
) == set(range(MIN_K, MAX_K + 1))

# Check that K=4 is marked as the final fixed K.
selected_row = selection_df[
    selection_df["K"] == FIXED_K
]

assert len(selected_row) == 1

assert bool(
    selected_row.iloc[0]["SelectedForFinalClustering"]
)


print("Dataset rows:", len(df))
print("Selected features:", len(clustering_features))

print(
    "Training preprocessing rows:",
    len(X_train_processed)
)

print(
    "Validation preprocessing rows:",
    len(X_validation_processed)
)

print(
    "Test preprocessing rows:",
    len(X_test_processed)
)

print(
    "Processed matrix shape:",
    X_processed.shape
)

print("\nFinal K-Means K (FIXED):", FIXED_K)

print(
    "Selected Agglomerative K:",
    best_agg_k
)

print(
    "Selected Agglomerative linkage:",
    best_agg_linkage
)

print(
    "Selected GMM components:",
    best_gmm_components
)

print(
    "Selected GMM covariance:",
    best_gmm_covariance
)

print("\nPreprocessor fitted on training data only.")
print("K-Means and GMM fitted on training data only.")
print("Agglomerative evaluated on a training-only sample.")
print("All algorithms used the same metric sample.")
print("Validation and test data were not used for model selection.")

print("\nK-Means analysis was performed for all configured K values.")
print(f"Final K-Means model uses the fixed K = {FIXED_K}.")

print("\nAll plots were saved without being displayed.")

print("\nAll output files saved in:")
print(OUTPUT_DIR.resolve())

print("\nClustering analysis completed successfully.")
