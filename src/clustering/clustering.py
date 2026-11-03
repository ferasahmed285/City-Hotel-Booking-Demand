# ============================================================
# HOTEL BOOKING DEMAND - CLUSTERING ANALYSIS
# Member 4 - Milestone 1
# ============================================================

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score
)

warnings.filterwarnings("ignore")
# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
CONFIG_FILE = BASE_DIR / "config.yaml"
# 
# ============================================================
# 1. LOAD AND VALIDATE CONFIGURATION
# ============================================================

# Always locate the project root, even when this script is inside src/clustering

if not CONFIG_FILE.exists():
    raise FileNotFoundError(
        f"Configuration file not found: {CONFIG_FILE}"
    )

with open(CONFIG_FILE, "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

if not isinstance(CONFIG, dict) or not CONFIG:
    raise ValueError(
        f"{CONFIG_FILE} is empty or does not contain a valid YAML mapping. "
        "Check that config.yaml contains the complete configuration."
    )

REQUIRED_SECTIONS = [
    "project",
    "data",
    "paths",
    "random",
    "cleaning",
    "feature_engineering",
    "features",
    "preprocessing",
    "outliers",
    "analysis",
    "plots",
    "kmeans",
    "stability",
    "feature_decisions",
]
missing_sections = [
    section
    for section in REQUIRED_SECTIONS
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

OUTPUT_DIR = (
    BASE_DIR
    / CONFIG["paths"]["output_dir"]
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Metric / PCA / Agglomerative settings
MAX_METRIC_SAMPLE = (
    CONFIG["analysis"]["max_metric_sample"]
)

MAX_PCA_SAMPLE = (
    CONFIG["analysis"]["max_pca_sample"]
)

MAX_AGGLOMERATIVE_SAMPLE = (
    CONFIG["analysis"]["max_agglomerative_sample"]
)

PLOT_DPI = CONFIG["plots"]["dpi"]


# K-Means settings
BASELINE_K = (
    CONFIG["kmeans"]["baseline_k"]
)

MIN_K = (
    CONFIG["kmeans"]["optimization"]["min_k"]
)

MAX_K = (
    CONFIG["kmeans"]["optimization"]["max_k"]
)

STABILITY_K_VALUES = (
    CONFIG["stability"]["k_values"]
)

MIN_ARI_MEAN = (
    CONFIG["kmeans"]["selection"]["min_ari_mean"]
)

MIN_ARI = (
    CONFIG["kmeans"]["selection"]["min_ari"]
)

MIN_CLUSTER_PERCENTAGE = (
    CONFIG["kmeans"]["selection"]["min_cluster_percentage"]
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


# Cleaning settings
GUEST_COLUMNS = (
    CONFIG["cleaning"]["guest_columns"]
)

ADR_MIN = (
    CONFIG["cleaning"]["adr_min"]
)

ADR_MAX = (
    CONFIG["cleaning"]["adr_max"]
)

MISSING_VALUES = (
    CONFIG["cleaning"]["missing_values"]
)


# Outlier settings
IQR_MULTIPLIER = (
    CONFIG["outliers"]["iqr_multiplier"]
)

LOG_SKEWNESS_THRESHOLD = (
    CONFIG["outliers"]["log_skewness_threshold"]
)

LOG_CANDIDATES = (
    CONFIG["outliers"]["log_candidates"]
)


# PCA / Agglomerative settings
PCA_COMPONENTS = (
    CONFIG["analysis"]["pca"]["components"]
)

AGG_LINKAGE_METHODS = (
    CONFIG["analysis"]["agglomerative"]["linkage_methods"]
)

AGG_MIN_K = (
    CONFIG["analysis"]["agglomerative"]["min_k"]
)

AGG_MAX_K = (
    CONFIG["analysis"]["agglomerative"]["max_k"]
)




# ============================================================
# 3. LOAD AND CLEAN DATA
# ============================================================

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}\n"
       "Check that data/H2.csv exists in the project folder."
    )

df = pd.read_csv(DATA_FILE)

print("\nOriginal dataset shape:", df.shape)

df.columns = df.columns.str.strip()


# Clean text columns
for col in df.select_dtypes(
    include=["object", "string"]
).columns:

    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
    )


# Replace common missing-value representations
df = df.replace(
    MISSING_VALUES,
    np.nan
)


# ============================================================
# REMOVE BOOKINGS WITH NO GUESTS
# ============================================================

if (
    CONFIG["cleaning"]["remove_no_guest_bookings"]
    and all(
        col in df.columns
        for col in GUEST_COLUMNS
    )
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

    no_guests = (
        total_guests == 0
    )

    print(
        "Rows removed because there were no guests:",
        int(no_guests.sum())
    )

    df = df.loc[
        ~no_guests
    ].copy()


# ============================================================
# VALIDATE ADR
# ============================================================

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

    df = df.loc[
        ~invalid_adr
    ].copy()


df = df.reset_index(drop=True)

print(
    "Cleaned dataset shape:",
    df.shape
)


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

feature_engineering = CONFIG[
    "feature_engineering"
]


# ------------------------------------------------------------
# TotalStay
# ------------------------------------------------------------

if feature_engineering[
    "total_stay"
]["enabled"]:

    stay_columns = feature_engineering[
        "total_stay"
    ]["columns"]

    if all(
        col in df.columns
        for col in stay_columns
    ):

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


# ------------------------------------------------------------
# TotalGuests
# ------------------------------------------------------------

if feature_engineering[
    "total_guests"
]["enabled"]:

    total_guest_columns = (
        feature_engineering[
            "total_guests"
        ]["columns"]
    )

    if all(
        col in df.columns
        for col in total_guest_columns
    ):

        df["TotalGuests"] = (
            df["Adults"].fillna(0)
            + df["Children"].fillna(0)
            + df["Babies"].fillna(0)
        )


# ------------------------------------------------------------
# HasCompany
# ------------------------------------------------------------

if feature_engineering[
    "has_company"
]["enabled"]:

    source_column = feature_engineering[
        "has_company"
    ]["source_column"]

    if source_column in df.columns:

        df["HasCompany"] = (
            df[source_column]
            .notna()
            .astype(int)
        )


# ------------------------------------------------------------
# HasAgent
# ------------------------------------------------------------

if feature_engineering[
    "has_agent"
]["enabled"]:

    source_column = feature_engineering[
        "has_agent"
    ]["source_column"]

    if source_column in df.columns:

        df["HasAgent"] = (
            df[source_column]
            .notna()
            .astype(int)
        )


# ------------------------------------------------------------
# HasSpecialRequests
# ------------------------------------------------------------

if feature_engineering[
    "has_special_requests"
]["enabled"]:

    source_column = feature_engineering[
        "has_special_requests"
    ]["source_column"]

    if source_column in df.columns:

        special_requests = pd.to_numeric(
            df[source_column],
            errors="coerce"
        ).fillna(0)

        df["HasSpecialRequests"] = (
            special_requests > 0
        ).astype(int)


print(
    "\nFeature engineering completed."
)


# ============================================================
# 5. SELECT CLUSTERING FEATURES
# ============================================================

numerical_features = (
    CONFIG["features"]["numerical"].copy()
)

categorical_features = (
    CONFIG["features"]["categorical"].copy()
)

excluded_features = (
    CONFIG["features"]["excluded"].copy()
)


# Keep only columns present in the dataset
numerical_features = [
    col
    for col in numerical_features
    if col in df.columns
]

categorical_features = [
    col
    for col in categorical_features
    if col in df.columns
]

clustering_features = (
    numerical_features
    + categorical_features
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


# Save feature list
pd.DataFrame({
    "Feature": clustering_features,
    "Type": [
        (
            "Numerical"
            if col in numerical_features
            else "Categorical"
        )
        for col in clustering_features
    ]
}).to_csv(
    OUTPUT_DIR
    / "selected_clustering_features.csv",
    index=False
)


X_cluster = df[
    clustering_features
].copy()


# ============================================================
# 6. SKEWNESS AND OUTLIER ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print(
    "SKEWNESS AND OUTLIER ANALYSIS"
)
print("=" * 70)


numeric_analysis = df.select_dtypes(
    include=np.number
)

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

    lower_bound = (
        q1
        - IQR_MULTIPLIER * iqr
    )

    upper_bound = (
        q3
        + IQR_MULTIPLIER * iqr
    )

    outlier_mask = (
        (valid < lower_bound)
        | (valid > upper_bound)
    )

    analysis_rows.append({
        "Feature": col,
        "MissingCount": int(
            series.isna().sum()
        ),
        "Skewness": float(
            valid.skew()
        ),
        "Q1": float(q1),
        "Q3": float(q3),
        "IQR": float(iqr),
        "LowerBound": float(
            lower_bound
        ),
        "UpperBound": float(
            upper_bound
        ),
        "OutlierCount": int(
            outlier_mask.sum()
        ),
        "OutlierPercentage": float(
            100
            * outlier_mask.sum()
            / len(valid)
        )
    })


skew_outlier_table = pd.DataFrame(
    analysis_rows
)


if not skew_outlier_table.empty:

    skew_outlier_table = (
        skew_outlier_table.sort_values(
            by="Skewness",
            key=lambda values:
            values.abs(),
            ascending=False
        )
    )

    print(
        skew_outlier_table.to_string(
            index=False
        )
    )

    skew_outlier_table.to_csv(
        OUTPUT_DIR
        / "skewness_outlier_analysis.csv",
        index=False
    )


# IQR outliers are identified but not
# automatically deleted because unusual
# hotel bookings can still be valid observations.


# ============================================================
# 7. NUMERICAL DISTRIBUTION PLOTS
# ============================================================

distribution_features = [
    col
    for col in numerical_features
    if col in df.columns
]


if distribution_features:

    n_cols = 3

    n_rows = int(
        np.ceil(
            len(distribution_features)
            / n_cols
        )
    )

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(
            15,
            4 * n_rows
        )
    )

    axes = np.asarray(
        axes
    ).reshape(-1)


    for i, col in enumerate(
        distribution_features
    ):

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

        axes[i].set_xlabel(
            col
        )

        axes[i].set_ylabel(
            "Frequency"
        )


    for i in range(
        len(distribution_features),
        len(axes)
    ):

        axes[i].axis("off")


    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "clustering_numeric_distributions.png",
        dpi=PLOT_DPI,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 8. PREPROCESSING
# ============================================================

log_features = []


for col in LOG_CANDIDATES:

    if col not in numerical_features:
        continue

    values = pd.to_numeric(
        df[col],
        errors="coerce"
    ).dropna()

    if values.empty:
        continue

    if (
        (values >= 0).all()
        and abs(
            values.skew()
        ) > LOG_SKEWNESS_THRESHOLD
    ):

        log_features.append(col)


regular_numeric_features = [
    col
    for col in numerical_features
    if col not in log_features
]


print("\nFeatures using log1p:")
print(log_features)

print("\nOther numerical features:")
print(regular_numeric_features)


# ------------------------------------------------------------
# Regular numerical pipeline
# ------------------------------------------------------------

numeric_imputation_strategy = (
    CONFIG["preprocessing"]
    ["numeric_imputation"]
    ["strategy"]
)

regular_numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy=
            numeric_imputation_strategy
        )
    ),
    (
        "scaler",
        StandardScaler()
    )
])


# ------------------------------------------------------------
# Log numerical pipeline
# ------------------------------------------------------------

log_numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy=
            numeric_imputation_strategy
        )
    ),
    (
        "log_transform",
        FunctionTransformer(
            np.log1p,
            feature_names_out=
            "one-to-one"
        )
    ),
    (
        "scaler",
        StandardScaler()
    )
])


# ------------------------------------------------------------
# Categorical pipeline
# ------------------------------------------------------------

categorical_imputation_strategy = (
    CONFIG["preprocessing"]
    ["categorical_imputation"]
    ["strategy"]
)

categorical_fill_value = (
    CONFIG["preprocessing"]
    ["categorical_imputation"]
    ["fill_value"]
)

one_hot_handle_unknown = (
    CONFIG["preprocessing"]
    ["one_hot_encoding"]
    ["handle_unknown"]
)

one_hot_min_frequency = (
    CONFIG["preprocessing"]
    ["one_hot_encoding"]
    ["min_frequency"]
)


categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy=
            categorical_imputation_strategy,
            fill_value=
            categorical_fill_value
        )
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown=
            one_hot_handle_unknown,
            min_frequency=
            one_hot_min_frequency
        )
    )
])


# ------------------------------------------------------------
# Column Transformer
# ------------------------------------------------------------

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


X_processed = (
    preprocessor.fit_transform(
        X_cluster
    )
)


if hasattr(
    X_processed,
    "toarray"
):

    X_processed = (
        X_processed.toarray()
    )


X_processed = np.asarray(
    X_processed,
    dtype=float
)


if not np.isfinite(
    X_processed
).all():

    raise ValueError(
        "Preprocessing produced "
        "NaN or infinite values."
    )


print(
    "\nPreprocessing completed."
)

print(
    "Processed matrix shape:",
    X_processed.shape
)


X_cluster.to_csv(
    OUTPUT_DIR
    / "clustering_input_features.csv",
    index=False
)


# ============================================================
# 9. METRIC HELPER FUNCTIONS
# ============================================================

def get_metric_sample(
    X,
    max_sample=MAX_METRIC_SAMPLE
):
    """
    Create a reproducible sample
    for metric calculation.
    """

    if len(X) <= max_sample:

        return (
            X,
            np.arange(len(X))
        )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    indices = rng.choice(
        len(X),
        size=max_sample,
        replace=False
    )

    return (
        X[indices],
        indices
    )


def evaluate_clustering(
    X,
    labels
):
    """
    Calculate Silhouette and
    Davies-Bouldin scores.
    """

    labels = np.asarray(
        labels
    )

    unique_labels = np.unique(
        labels
    )

    if (
        len(unique_labels) < 2
        or len(unique_labels)
        >= len(labels)
    ):

        return {
            "Silhouette": np.nan,
            "DaviesBouldin": np.nan
        }

    return {
        "Silhouette":
            silhouette_score(
                X,
                labels
            ),

        "DaviesBouldin":
            davies_bouldin_score(
                X,
                labels
            )
    }


def cluster_size_statistics(
    labels
):
    """
    Calculate cluster-size
    statistics.
    """

    percentages = (
        pd.Series(labels)
        .value_counts(
            normalize=True
        )
        * 100
    )

    return {
        "SmallestClusterPercentage":
            float(
                percentages.min()
            ),

        "LargestClusterPercentage":
            float(
                percentages.max()
            ),

        "NumberOfClusters":
            int(
                percentages.size
            )
    }


X_metric, metric_indices = (
    get_metric_sample(
        X_processed
    )
)


# ============================================================
# 10. BASELINE K-MEANS
# ============================================================

print("\n" + "=" * 70)
print("BASELINE K-MEANS")
print("=" * 70)


baseline_model = KMeans(
    n_clusters=BASELINE_K,
    random_state=RANDOM_STATE,
    n_init=KMEANS_N_INIT_OPTIMIZATION
)


baseline_labels = (
    baseline_model.fit_predict(
        X_processed
    )
)


baseline_metrics = (
    evaluate_clustering(
        X_metric,
        baseline_labels[
            metric_indices
        ]
    )
)


baseline_sizes = (
    cluster_size_statistics(
        baseline_labels
    )
)


print(
    "Baseline K:",
    BASELINE_K
)

print(
    "Silhouette Score:",
    baseline_metrics[
        "Silhouette"
    ]
)

print(
    "Davies-Bouldin Index:",
    baseline_metrics[
        "DaviesBouldin"
    ]
)

print(
    "Cluster sizes:",
    pd.Series(
        baseline_labels
    )
    .value_counts()
    .sort_index()
    .to_dict()
)


pd.DataFrame([{
    "K": BASELINE_K,
    **baseline_metrics,
    **baseline_sizes
}]).to_csv(
    OUTPUT_DIR
    / "baseline_kmeans_metrics.csv",
    index=False
)


# ============================================================
# 11. K-MEANS OPTIMIZATION
# ============================================================

print("\n" + "=" * 70)
print("K-MEANS OPTIMIZATION")
print("=" * 70)


optimization_rows = []

kmeans_models = {}
kmeans_labels = {}


for k in range(
    MIN_K,
    MAX_K + 1
):

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=
        KMEANS_N_INIT_OPTIMIZATION
    )


    labels = model.fit_predict(
        X_processed
    )


    metrics = evaluate_clustering(
        X_metric,
        labels[
            metric_indices
        ]
    )


    size_stats = (
        cluster_size_statistics(
            labels
        )
    )


    optimization_rows.append({
        "K": k,
        "Inertia":
            model.inertia_,
        **metrics,
        **size_stats
    })


    kmeans_models[k] = model
    kmeans_labels[k] = labels


optimization_df = pd.DataFrame(
    optimization_rows
)


print(
    optimization_df.to_string(
        index=False
    )
)


optimization_df.to_csv(
    OUTPUT_DIR
    / "kmeans_optimization_metrics.csv",
    index=False
)


# ------------------------------------------------------------
# Elbow plot
# ------------------------------------------------------------

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    optimization_df["K"],
    optimization_df["Inertia"],
    marker="o"
)

plt.xlabel(
    "Number of clusters (K)"
)

plt.ylabel(
    "Inertia"
)

plt.title(
    "K-Means Elbow Method"
)

plt.xticks(
    range(
        MIN_K,
        MAX_K + 1
    )
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "kmeans_elbow.png",
    dpi=PLOT_DPI,
    bbox_inches="tight"
)

plt.close()


# ------------------------------------------------------------
# Silhouette plot
# ------------------------------------------------------------

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    optimization_df["K"],
    optimization_df["Silhouette"],
    marker="o"
)

plt.xlabel(
    "Number of clusters (K)"
)

plt.ylabel(
    "Silhouette Score"
)

plt.title(
    "K-Means Silhouette Score"
)

plt.xticks(
    range(
        MIN_K,
        MAX_K + 1
    )
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "kmeans_silhouette.png",
    dpi=PLOT_DPI,
    bbox_inches="tight"
)

plt.close()


# ------------------------------------------------------------
# Davies-Bouldin plot
# ------------------------------------------------------------

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    optimization_df["K"],
    optimization_df["DaviesBouldin"],
    marker="o"
)

plt.xlabel(
    "Number of clusters (K)"
)

plt.ylabel(
    "Davies-Bouldin Index"
)

plt.title(
    "K-Means Davies-Bouldin Index"
)

plt.xticks(
    range(
        MIN_K,
        MAX_K + 1
    )
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "kmeans_davies_bouldin.png",
    dpi=PLOT_DPI,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. K-MEANS STABILITY ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print(
    "K-MEANS STABILITY ANALYSIS"
)
print("=" * 70)


stability_rows = []
stability_labels = {}


for k in STABILITY_K_VALUES:

    labels_by_seed = {}


    for seed in RANDOM_SEEDS:

        model = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=
            KMEANS_N_INIT_STABILITY
        )

        labels_by_seed[seed] = (
            model.fit_predict(
                X_processed
            )
        )


    stability_labels[k] = (
        labels_by_seed
    )


    pairwise_ari = []


    for i in range(
        len(RANDOM_SEEDS)
    ):

        for j in range(
            i + 1,
            len(RANDOM_SEEDS)
        ):

            seed_a = RANDOM_SEEDS[i]
            seed_b = RANDOM_SEEDS[j]


            ari = adjusted_rand_score(
                labels_by_seed[seed_a],
                labels_by_seed[seed_b]
            )


            pairwise_ari.append(
                ari
            )


    stability_rows.append({
        "K": k,

        "MeanARI":
            float(
                np.mean(
                    pairwise_ari
                )
            ),

        "MinARI":
            float(
                np.min(
                    pairwise_ari
                )
            ),

        "MaxARI":
            float(
                np.max(
                    pairwise_ari
                )
            )
    })


stability_df = pd.DataFrame(
    stability_rows
)


print(
    stability_df.to_string(
        index=False
    )
)


stability_df.to_csv(
    OUTPUT_DIR
    / "kmeans_stability.csv",
    index=False
)


# ============================================================
# 13. SELECT THE FINAL K
# ============================================================

print("\n" + "=" * 70)
print(
    "SELECTING FINAL K"
)
print("=" * 70)


selection_df = (
    optimization_df.merge(
        stability_df,
        on="K",
        how="left"
    )
)


selection_df["Stable"] = (
    (
        selection_df["MeanARI"]
        >= MIN_ARI_MEAN
    )
    &
    (
        selection_df["MinARI"]
        >= MIN_ARI
    )
)


selection_df[
    "ClusterSizeOK"
] = (
    selection_df[
        "SmallestClusterPercentage"
    ]
    >= MIN_CLUSTER_PERCENTAGE
)


eligible = selection_df[
    selection_df["Stable"]
    &
    selection_df["ClusterSizeOK"]
    &
    selection_df["Silhouette"].notna()
].copy()


if not eligible.empty:

    eligible = (
        eligible.sort_values(
            by=[
                "Silhouette",
                "DaviesBouldin"
            ],
            ascending=[
                False,
                True
            ]
        )
    )


    best_k = int(
        eligible.iloc[0]["K"]
    )


else:

    fallback = selection_df[
        selection_df["MeanARI"].notna()
        &
        selection_df["Silhouette"].notna()
        &
        selection_df["ClusterSizeOK"]
    ].copy()


    if not fallback.empty:

        fallback = (
            fallback.sort_values(
                by=[
                    "Silhouette",
                    "DaviesBouldin"
                ],
                ascending=[
                    False,
                    True
                ]
            )
        )


        best_k = int(
            fallback.iloc[0]["K"]
        )


    else:

        fallback = optimization_df[
            optimization_df[
                "ClusterSizeOK"
            ]
            &
            optimization_df[
                "Silhouette"
            ].notna()
        ].copy()


        if fallback.empty:

            best_k = BASELINE_K

        else:

            fallback = (
                fallback.sort_values(
                    by=[
                        "Silhouette",
                        "DaviesBouldin"
                    ],
                    ascending=[
                        False,
                        True
                    ]
                )
            )


            best_k = int(
                fallback.iloc[0]["K"]
            )


print(
    "Selected K:",
    best_k
)


selection_df.to_csv(
    OUTPUT_DIR
    / "kmeans_k_selection.csv",
    index=False
)


# ============================================================
# 14. FIT FINAL K-MEANS MODEL
# ============================================================

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=RANDOM_STATE,
    n_init=KMEANS_N_INIT_FINAL
)


final_labels = (
    final_kmeans.fit_predict(
        X_processed
    )
)


df["Cluster"] = final_labels


print(
    "\nFinal cluster counts:"
)

print(
    df["Cluster"]
    .value_counts()
    .sort_index()
)


df.to_csv(
    OUTPUT_DIR
    / "hotel_bookings_with_clusters.csv",
    index=False
)


# ============================================================
# 15. CLUSTER PROFILING
# ============================================================

print("\n" + "=" * 70)
print(
    "FINAL CLUSTER PROFILING"
)
print("=" * 70)


def save_cluster_profiles(
    data,
    labels,
    k,
    prefix="final"
):
    """
    Save cluster sizes,
    numeric summaries and
    categorical modes.
    """

    profile_data = data.copy()

    profile_data["Cluster"] = (
        np.asarray(labels)
    )


    # --------------------------------------------------------
    # Cluster sizes
    # --------------------------------------------------------

    cluster_sizes = (
        profile_data["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(
            name="Count"
        )
    )


    cluster_sizes["Percentage"] = (
        100
        * cluster_sizes["Count"]
        / len(profile_data)
    )


    cluster_sizes.to_csv(
        OUTPUT_DIR
        / f"{prefix}_cluster_sizes_k{k}.csv",
        index=False
    )


    # --------------------------------------------------------
    # Numeric summaries
    # --------------------------------------------------------

    numeric_cols = [
        col
        for col in numerical_features
        if col in profile_data.columns
    ]


    if numeric_cols:

        numeric_medians = (
            profile_data
            .groupby("Cluster")
            [numeric_cols]
            .median()
        )


        numeric_means = (
            profile_data
            .groupby("Cluster")
            [numeric_cols]
            .mean()
        )


        numeric_medians.to_csv(
            OUTPUT_DIR
            / f"{prefix}_numeric_medians_k{k}.csv"
        )


        numeric_means.to_csv(
            OUTPUT_DIR
            / f"{prefix}_numeric_means_k{k}.csv"
        )


        print(
            "\nNumerical medians:"
        )

        print(
            numeric_medians
        )


    # --------------------------------------------------------
    # Categorical modes
    # --------------------------------------------------------

    categorical_rows = []


    for (
        cluster_id,
        group
    ) in profile_data.groupby(
        "Cluster"
    ):

        for col in categorical_features:

            if col not in group.columns:
                continue


            modes = group[col].mode(
                dropna=True
            )


            categorical_rows.append({
                "Cluster":
                    cluster_id,

                "Feature":
                    col,

                "Mode":
                    (
                        str(
                            modes.iloc[0]
                        )
                        if not modes.empty
                        else "Unknown"
                    )
            })


    categorical_profile = (
        pd.DataFrame(
            categorical_rows
        )
    )


    categorical_profile.to_csv(
        OUTPUT_DIR
        / f"{prefix}_categorical_modes_k{k}.csv",
        index=False
    )


    print(
        "\nCategorical modes:"
    )

    print(
        categorical_profile
    )


    # --------------------------------------------------------
    # Cluster assignments
    # --------------------------------------------------------

    assignments = pd.DataFrame({
        "RowIndex":
            np.arange(
                len(labels)
            ),

        "Cluster":
            labels
    })


    assignments.to_csv(
        OUTPUT_DIR
        / f"{prefix}_assignments_k{k}.csv",
        index=False
    )


    return cluster_sizes


final_cluster_sizes = (
    save_cluster_profiles(
        df.drop(
            columns=["Cluster"],
            errors="ignore"
        ),
        final_labels,
        best_k,
        prefix="final"
    )
)


# ============================================================
# 16. PCA VISUALIZATION
# ============================================================

print(
    "\nCreating PCA visualization..."
)


if len(X_processed) > MAX_PCA_SAMPLE:

    pca_indices = (
        np.random.default_rng(
            RANDOM_STATE
        ).choice(
            len(X_processed),
            size=MAX_PCA_SAMPLE,
            replace=False
        )
    )

else:

    pca_indices = np.arange(
        len(X_processed)
    )


X_pca_input = (
    X_processed[pca_indices]
)

labels_pca = (
    final_labels[pca_indices]
)


pca = PCA(
    n_components=PCA_COMPONENTS,
    random_state=RANDOM_STATE
)


X_pca = pca.fit_transform(
    X_pca_input
)


pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Cluster": labels_pca
})


plt.figure(
    figsize=(10, 7)
)


for cluster_id in sorted(
    pca_df["Cluster"].unique()
):

    cluster_points = pca_df[
        pca_df["Cluster"]
        == cluster_id
    ]


    plt.scatter(
        cluster_points["PC1"],
        cluster_points["PC2"],
        label=
        f"Cluster {cluster_id}",
        alpha=0.5,
        s=12
    )


plt.xlabel(
    "Principal Component 1"
)

plt.ylabel(
    "Principal Component 2"
)

plt.title(
    "PCA Visualization of "
    f"K-Means Clusters (K={best_k})"
)

plt.legend()

plt.tight_layout()


plt.savefig(
    OUTPUT_DIR
    / "final_clusters_pca.png",
    dpi=PLOT_DPI,
    bbox_inches="tight"
)

plt.close()


pca_df.to_csv(
    OUTPUT_DIR
    / "final_clusters_pca_coordinates.csv",
    index=False
)


print(
    "PCA explained variance "
    "(PC1 + PC2):",
    round(
        float(
            pca.explained_variance_ratio_
            .sum()
        ),
        4
    )
)


# ============================================================
# 17. FINAL K-MEANS STABILITY TEST
# ============================================================

print("\n" + "=" * 70)
print(
    "FINAL K-MEANS STABILITY TEST"
)
print("=" * 70)


final_stability_pairs = []
labels_by_seed = {}


for seed in RANDOM_SEEDS:

    model = KMeans(
        n_clusters=best_k,
        random_state=seed,
        n_init=
        KMEANS_N_INIT_STABILITY
    )


    labels_by_seed[seed] = (
        model.fit_predict(
            X_processed
        )
    )


for i in range(
    len(RANDOM_SEEDS)
):

    for j in range(
        i + 1,
        len(RANDOM_SEEDS)
    ):

        seed_a = RANDOM_SEEDS[i]
        seed_b = RANDOM_SEEDS[j]


        ari = adjusted_rand_score(
            labels_by_seed[seed_a],
            labels_by_seed[seed_b]
        )


        final_stability_pairs.append({
            "K": best_k,
            "SeedA": seed_a,
            "SeedB": seed_b,
            "ARI": ari
        })


final_stability_df = pd.DataFrame(
    final_stability_pairs
)


final_stability_df.to_csv(
    OUTPUT_DIR
    / "final_kmeans_stability_pairs.csv",
    index=False
)


print(
    final_stability_df.to_string(
        index=False
    )
)


# ============================================================
# 18. AGGLOMERATIVE CLUSTERING COMPARISON
# ============================================================

print("\n" + "=" * 70)
print(
    "AGGLOMERATIVE CLUSTERING COMPARISON"
)
print("=" * 70)


if len(X_processed) > (
    MAX_AGGLOMERATIVE_SAMPLE
):

    agg_indices = (
        np.random.default_rng(
            RANDOM_STATE
        ).choice(
            len(X_processed),
            size=
            MAX_AGGLOMERATIVE_SAMPLE,
            replace=False
        )
    )

    X_agg = (
        X_processed[
            agg_indices
        ]
    )

else:

    agg_indices = np.arange(
        len(X_processed)
    )

    X_agg = X_processed


agg_rows = []


for linkage_method in (
    AGG_LINKAGE_METHODS
):

    for k in range(
        AGG_MIN_K,
        AGG_MAX_K + 1
    ):

        model = (
            AgglomerativeClustering(
                n_clusters=k,
                linkage=
                linkage_method
            )
        )


        labels = (
            model.fit_predict(
                X_agg
            )
        )


        metrics = (
            evaluate_clustering(
                X_agg,
                labels
            )
        )


        size_stats = (
            cluster_size_statistics(
                labels
            )
        )


        agg_rows.append({
            "Linkage":
                linkage_method,

            "K":
                k,

            **metrics,

            **size_stats
        })


agg_df = pd.DataFrame(
    agg_rows
)


print(
    agg_df.to_string(
        index=False
    )
)


agg_df.to_csv(
    OUTPUT_DIR
    / "agglomerative_comparison.csv",
    index=False
)


# ============================================================
# K-MEANS VS AGGLOMERATIVE-WARD
# ============================================================

kmeans_comparison_model = KMeans(
    n_clusters=best_k,
    random_state=RANDOM_STATE,
    n_init=KMEANS_N_INIT_COMPARISON
)


kmeans_comparison_labels = (
    kmeans_comparison_model
    .fit_predict(X_agg)
)


agg_comparison_model = (
    AgglomerativeClustering(
        n_clusters=best_k,
        linkage="ward"
    )
)


agg_comparison_labels = (
    agg_comparison_model
    .fit_predict(X_agg)
)


comparison_rows = []


for algorithm, labels in [
    (
        "KMeans",
        kmeans_comparison_labels
    ),
    (
        "Agglomerative-Ward",
        agg_comparison_labels
    )
]:

    comparison_rows.append({
        "Algorithm":
            algorithm,

        "K":
            best_k,

        **evaluate_clustering(
            X_agg,
            labels
        ),

        **cluster_size_statistics(
            labels
        )
    })


algorithm_comparison_df = (
    pd.DataFrame(
        comparison_rows
    )
)


print(
    "\nK-Means vs Agglomerative:"
)

print(
    algorithm_comparison_df
    .to_string(index=False)
)


algorithm_comparison_df.to_csv(
    OUTPUT_DIR
    / "algorithm_comparison.csv",
    index=False
)


# ============================================================
# 19. SAVE CONFIGURATION / FEATURE DECISIONS
# ============================================================

print("\nSaving configuration documentation...")


# Save feature decisions
decision_rows = []


for feature, decision_data in (
    CONFIG["feature_decisions"].items()
):

    decision_rows.append({
        "Feature":
            feature,

        "Decision":
            decision_data["decision"],

        "Reason":
            decision_data["reason"]
    })


feature_decisions_df = (
    pd.DataFrame(
        decision_rows
    )
)


feature_decisions_df.to_csv(
    OUTPUT_DIR
    / "feature_decisions.csv",
    index=False
)


# Save final configuration values
config_summary = {
    "RandomState":
        RANDOM_STATE,

    "BestK":
        best_k,

    "BaselineK":
        BASELINE_K,

    "MinK":
        MIN_K,

    "MaxK":
        MAX_K,

    "MinARI":
        MIN_ARI,

    "MinMeanARI":
        MIN_ARI_MEAN,

    "MinClusterPercentage":
        MIN_CLUSTER_PERCENTAGE,

    "MetricSample":
        MAX_METRIC_SAMPLE,

    "PCASample":
        MAX_PCA_SAMPLE,

    "AgglomerativeSample":
        MAX_AGGLOMERATIVE_SAMPLE
}


pd.DataFrame(
    [config_summary]
).to_csv(
    OUTPUT_DIR
    / "clustering_configuration_summary.csv",
    index=False
)


# ============================================================
# 20. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print(
    "FINAL VALIDATION"
)
print("=" * 70)


assert len(final_labels) == len(df), (
    "Number of cluster labels "
    "does not match dataset rows."
)


assert np.isfinite(
    X_processed
).all(), (
    "Processed matrix contains "
    "NaN or infinite values."
)


assert df["Cluster"].notna().all(), (
    "Some rows do not have "
    "a cluster assignment."
)


print(
    "Dataset rows:",
    len(df)
)

print(
    "Selected features:",
    len(clustering_features)
)

print(
    "Processed matrix shape:",
    X_processed.shape
)

print(
    "Selected K:",
    best_k
)

print(
    "Final number of clusters:",
    df["Cluster"].nunique()
)


print(
    "\nAll output files saved in:"
)

print(
    OUTPUT_DIR.resolve()
)


print(
    "\nClustering analysis "
    "completed successfully."
)