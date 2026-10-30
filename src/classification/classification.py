"""Baseline cancellation classifiers with train-only preprocessing."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from src.classification.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _normalize_categorical_missing_values(frame):
    """Convert pandas ``pd.NA`` values to NumPy NaN for sklearn imputers."""

    return frame.astype(object).where(frame.notna(), np.nan)


def make_preprocessor() -> ColumnTransformer:
    """Build the shared preprocessing stage; estimators fit it on train only."""

    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            (
                "normalize_missing",
                FunctionTransformer(
                    _normalize_categorical_missing_values,
                    feature_names_out="one-to-one",
                ),
            ),
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def get_classification_models() -> dict[str, Pipeline]:
    """Return three reproducible baseline pipelines requested for M1."""

    estimators = {
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="uniform", n_jobs=-1),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        "Linear SVM": LinearSVC(random_state=42, max_iter=5000),
    }
    return {
        name: Pipeline(
            steps=[("preprocess", make_preprocessor()), ("classifier", estimator)]
        )
        for name, estimator in estimators.items()
    }


def train_classification_models(X_train, y_train) -> dict[str, Pipeline]:
    """Fit baseline pipelines using only the rows supplied as training data."""

    trained = {}
    for name, model in get_classification_models().items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"{name} training completed.")
    return trained
