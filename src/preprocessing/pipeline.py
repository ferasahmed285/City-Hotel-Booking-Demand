"""Leakage-safe feature engineering and preprocessing pipelines for H2."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DEFAULT_NUMERIC_FEATURES: tuple[str, ...] = (
    "LeadTime",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "TotalStay",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
)

DEFAULT_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
    "HasCompany",
    "HasAgent",
)

DEFAULT_LOG_FEATURES: tuple[str, ...] = (
    "LeadTime",
    "TotalStay",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "DaysInWaitingList",
)

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
    }
)


class _NumericToFloat64(BaseEstimator, TransformerMixin):
    """Convert numeric columns/arrays with pandas nullable dtypes to float64."""

    def fit(self, X: Any, y: Any = None) -> "_NumericToFloat64":
        return self

    def transform(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            cols = [
                pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64)
                for col in X.columns
            ]
            if not cols:
                return np.empty((len(X), 0), dtype=np.float64)
            return np.column_stack(cols)
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        out = np.empty(arr.shape, dtype=np.float64)
        for idx in range(arr.shape[1]):
            out[:, idx] = pd.to_numeric(
                pd.Series(arr[:, idx]), errors="coerce"
            ).to_numpy(dtype=np.float64)
        return out


class _CategoricalToObjectNaN(BaseEstimator, TransformerMixin):
    """Normalize pandas NA/string columns to clean Python str/np.nan object array."""

    def fit(self, X: Any, y: Any = None) -> "_CategoricalToObjectNaN":
        return self

    def transform(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            cols: list[np.ndarray] = []
            for col in X.columns:
                series = X[col]
                normalized = [
                    np.nan if pd.isna(val) else str(val) for val in series.tolist()
                ]
                cols.append(np.asarray(normalized, dtype=object))
            if not cols:
                return np.empty((len(X), 0), dtype=object)
            return np.column_stack(cols)
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        out = np.empty(arr.shape, dtype=object)
        for r in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                val = arr[r, c]
                out[r, c] = np.nan if pd.isna(val) else str(val)
        return out


def engineer_features(df: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Create deterministic, leakage-free derived features without mutating input."""

    frame = df.copy()
    fe_cfg = (config or {}).get("feature_engineering", {})

    total_stay_cfg = fe_cfg.get("total_stay", {})
    if total_stay_cfg.get("enabled", True):
        cols = total_stay_cfg.get("columns", ["StaysInWeekendNights", "StaysInWeekNights"])
        if all(c in frame.columns for c in cols):
            frame["TotalStay"] = sum(
                pd.to_numeric(frame[c], errors="coerce").fillna(0) for c in cols
            )

    has_company_cfg = fe_cfg.get("has_company", {})
    if has_company_cfg.get("enabled", True):
        src = has_company_cfg.get("source_column", "Company")
        if src in frame.columns:
            frame["HasCompany"] = frame[src].notna().astype(int)

    has_agent_cfg = fe_cfg.get("has_agent", {})
    if has_agent_cfg.get("enabled", True):
        src = has_agent_cfg.get("source_column", "Agent")
        if src in frame.columns:
            frame["HasAgent"] = frame[src].notna().astype(int)

    return frame


def _clip_non_negative_log1p(values: np.ndarray) -> np.ndarray:
    """Apply log1p safely after clipping negative values to zero."""

    arr = np.asarray(values, dtype=np.float64)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


def select_task_features(
    df: pd.DataFrame,
    *,
    task: str,
    config: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) audited against task leakage rules."""

    task_name = task.strip().lower()
    if task_name not in {"regression", "classification", "clustering"}:
        raise ValueError(f"Unsupported task: {task!r}")

    cfg = config or {}
    data_cfg = cfg.get("data", {})
    reg_target = data_cfg.get("regression_target", "ADR")
    clf_target = data_cfg.get("classification_target", "IsCanceled")

    num_cols = [c for c in DEFAULT_NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in DEFAULT_CATEGORICAL_FEATURES if c in df.columns]

    blocked = set(FORBIDDEN_LEAKAGE_COLUMNS) | {reg_target, clf_target}
    if task_name == "regression":
        blocked.update({"AssignedRoomType", "BookingChanges"})

    num_cols = [c for c in num_cols if c not in blocked]
    cat_cols = [c for c in cat_cols if c not in blocked]

    return num_cols, cat_cols


def build_preprocessing_pipeline(
    numeric_features: list[str] | tuple[str, ...],
    categorical_features: list[str] | tuple[str, ...],
    *,
    config: dict[str, Any] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a reusable scikit-learn preprocessing ColumnTransformer."""

    cfg = config or {}
    prep_cfg = cfg.get("preprocessing", {})
    num_strategy = prep_cfg.get("numeric_imputation", {}).get("strategy", "median")
    cat_fill = str(prep_cfg.get("categorical_imputation", {}).get("fill_value", "Unknown"))
    ohe_cfg = prep_cfg.get("one_hot_encoding", {})
    min_freq = ohe_cfg.get("min_frequency", 0.005)

    log_cfg = cfg.get("outliers", {}).get("log_candidates", list(DEFAULT_LOG_FEATURES))
    log_cols = [c for c in numeric_features if c in set(log_cfg)]
    plain_num_cols = [c for c in numeric_features if c not in set(log_cols)]
    cat_cols = list(categorical_features)

    transformers: list[tuple[str, Any, list[str]]] = []

    if log_cols:
        log_steps: list[tuple[str, Any]] = [
            ("to_float", _NumericToFloat64()),
            ("imputer", SimpleImputer(strategy=num_strategy)),
            ("log1p", FunctionTransformer(_clip_non_negative_log1p, feature_names_out="one-to-one")),
        ]
        if scale_numeric:
            log_steps.append(("scaler", StandardScaler()))
        transformers.append(("log_num", Pipeline(log_steps), log_cols))

    if plain_num_cols:
        num_steps: list[tuple[str, Any]] = [
            ("to_float", _NumericToFloat64()),
            ("imputer", SimpleImputer(strategy=num_strategy)),
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), plain_num_cols))

    if cat_cols:
        cat_steps: list[tuple[str, Any]] = [
            ("to_obj", _CategoricalToObjectNaN()),
            ("imputer", SimpleImputer(strategy="constant", fill_value=cat_fill)),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_freq,
                    sparse_output=False,
                ),
            ),
        ]
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))

    if not transformers:
        raise ValueError("At least one numeric or categorical feature must be provided")

    return ColumnTransformer(transformers=transformers, remainder="drop")
