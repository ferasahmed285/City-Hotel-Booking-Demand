"""PCA and LDA experiments and fair pipeline comparisons for City Hotel (H2)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def fit_pca_analysis(
    X_train_prepared: np.ndarray,
    *,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit full-rank PCA on prepared training features to inspect variance."""

    arr = np.asarray(X_train_prepared, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("X_train_prepared must be a 2D array with at least 2 rows")

    max_components = min(arr.shape[0], arr.shape[1])
    pca = PCA(n_components=max_components, random_state=random_state)
    pca.fit(arr)

    explained_ratio = pca.explained_variance_ratio_
    cumulative_ratio = np.cumsum(explained_ratio)

    return {
        "pca": pca,
        "n_features_in": int(arr.shape[1]),
        "max_components": int(max_components),
        "explained_variance_ratio": explained_ratio,
        "cumulative_explained_variance": cumulative_ratio,
    }


def select_n_components_for_variance(
    cumulative_explained_variance: np.ndarray,
    *,
    variance_threshold: float = 0.95,
) -> int:
    """Select the smallest component count reaching the target variance ratio."""

    if not 0.0 < variance_threshold <= 1.0:
        raise ValueError("variance_threshold must be in (0, 1]")

    cum = np.asarray(cumulative_explained_variance, dtype=np.float64)
    if cum.ndim != 1 or cum.size == 0:
        raise ValueError("cumulative_explained_variance must be a non-empty 1D array")

    indices = np.flatnonzero(cum >= variance_threshold)
    if indices.size == 0:
        return int(cum.size)
    return int(indices[0] + 1)


def make_pca_pipeline(
    preprocessor: Any,
    *,
    n_components: int | float = 0.95,
    estimator: BaseEstimator | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Create a leakage-safe pipeline: preprocessor -> PCA -> optional estimator."""

    pca_step = PCA(n_components=n_components, random_state=random_state)
    steps: list[tuple[str, Any]] = [
        ("preprocessor", clone(preprocessor)),
        ("pca", pca_step),
    ]
    if estimator is not None:
        steps.append(("model", clone(estimator)))
    return Pipeline(steps)


def make_lda_pipeline(
    preprocessor: Any,
    *,
    n_components: int | None = None,
    estimator: BaseEstimator | None = None,
) -> Pipeline:
    """Create a leakage-safe pipeline: preprocessor -> LDA -> optional estimator."""

    lda_kwargs: dict[str, Any] = {}
    if n_components is not None:
        lda_kwargs["n_components"] = n_components
    lda_step = LinearDiscriminantAnalysis(**lda_kwargs)

    steps: list[tuple[str, Any]] = [
        ("preprocessor", clone(preprocessor)),
        ("lda", lda_step),
    ]
    if estimator is not None:
        steps.append(("model", clone(estimator)))
    return Pipeline(steps)


def compare_pca_models(
    preprocessor: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray | pd.Series,
    *,
    task: str = "regression",
    n_components: int | float = 0.95,
    random_state: int = 42,
    models: dict[str, BaseEstimator] | None = None,
) -> pd.DataFrame:
    """Compare 2+ supervised models with and without PCA on a shared split."""

    task_name = task.strip().lower()
    y_tr = np.asarray(y_train)
    y_ev = np.asarray(y_eval)

    if models is None:
        if task_name == "regression":
            models = {
                "ridge": Ridge(random_state=random_state),
                "random_forest_regressor": RandomForestRegressor(
                    n_estimators=50,
                    max_depth=12,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            }
        elif task_name == "classification":
            models = {
                "logistic_regression": LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                ),
                "random_forest_classifier": RandomForestClassifier(
                    n_estimators=50,
                    max_depth=12,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            }
        else:
            raise ValueError(f"Unsupported task for PCA comparison: {task!r}")

    if len(models) < 2:
        raise ValueError("Provide at least two models to compare with and without PCA")

    rows: list[dict[str, Any]] = []

    for model_name, base_estimator in models.items():
        for use_pca in (False, True):
            steps: list[tuple[str, Any]] = [("preprocessor", clone(preprocessor))]
            if use_pca:
                steps.append(
                    ("pca", PCA(n_components=n_components, random_state=random_state))
                )
            steps.append(("model", clone(base_estimator)))
            pipe = Pipeline(steps)

            t0 = time.perf_counter()
            pipe.fit(X_train, y_tr)
            train_time_sec = time.perf_counter() - t0

            preds = pipe.predict(X_eval)
            row: dict[str, Any] = {
                "task": task_name,
                "model": model_name,
                "representation": f"pca({n_components})" if use_pca else "original",
                "used_pca": use_pca,
                "train_time_sec": round(train_time_sec, 4),
            }

            if task_name == "regression":
                mse = float(mean_squared_error(y_ev, preds))
                row["mae"] = float(mean_absolute_error(y_ev, preds))
                row["rmse"] = float(np.sqrt(mse))
                row["r2"] = float(r2_score(y_ev, preds))
            else:
                row["accuracy"] = float(accuracy_score(y_ev, preds))
                row["precision"] = float(
                    precision_score(y_ev, preds, zero_division=0)
                )
                row["recall"] = float(recall_score(y_ev, preds, zero_division=0))
                row["f1"] = float(f1_score(y_ev, preds, zero_division=0))
                if hasattr(pipe, "predict_proba") and len(np.unique(y_ev)) == 2:
                    probs = pipe.predict_proba(X_eval)[:, 1]
                    row["roc_auc"] = float(roc_auc_score(y_ev, probs))

            rows.append(row)

    return pd.DataFrame(rows)


def compare_original_pca_lda(
    preprocessor: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray | pd.Series,
    *,
    classifier: BaseEstimator | None = None,
    pca_components: int | float = 0.95,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare Original vs PCA vs LDA feature spaces for a classifier."""

    clf = (
        LogisticRegression(max_iter=1000, random_state=random_state)
        if classifier is None
        else classifier
    )
    y_tr = np.asarray(y_train)
    y_ev = np.asarray(y_eval)

    representations: dict[str, list[tuple[str, Any]]] = {
        "original": [
            ("preprocessor", clone(preprocessor)),
            ("model", clone(clf)),
        ],
        f"pca({pca_components})": [
            ("preprocessor", clone(preprocessor)),
            ("pca", PCA(n_components=pca_components, random_state=random_state)),
            ("model", clone(clf)),
        ],
        "lda": [
            ("preprocessor", clone(preprocessor)),
            ("lda", LinearDiscriminantAnalysis()),
            ("model", clone(clf)),
        ],
    }

    results: list[dict[str, Any]] = []
    for rep_name, steps in representations.items():
        pipe = Pipeline(steps)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_tr)
        train_time_sec = time.perf_counter() - t0

        preds = pipe.predict(X_eval)
        entry: dict[str, Any] = {
            "representation": rep_name,
            "classifier": type(clone(clf)).__name__,
            "train_time_sec": round(train_time_sec, 4),
            "accuracy": float(accuracy_score(y_ev, preds)),
            "precision": float(precision_score(y_ev, preds, zero_division=0)),
            "recall": float(recall_score(y_ev, preds, zero_division=0)),
            "f1": float(f1_score(y_ev, preds, zero_division=0)),
        }
        if hasattr(pipe, "predict_proba") and len(np.unique(y_ev)) == 2:
            probs = pipe.predict_proba(X_eval)[:, 1]
            entry["roc_auc"] = float(roc_auc_score(y_ev, probs))
        results.append(entry)

    return pd.DataFrame(results)
