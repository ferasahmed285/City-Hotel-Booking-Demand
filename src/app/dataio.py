"""Shared data access for the CLI command handlers.

Loads H2 through the read-only loader and the single shared split, then slices
feature matrices and targets for a task. The split's test indices are returned
only through :func:`get_test_xy`, which the evaluate command calls; train and
tune use :func:`get_train_validation_xy` and never see the test rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.app.registry import feature_contract
from src.data.load import load_h2
from src.data.split import Split, load_split

def _clean_idx(frame: pd.DataFrame, idx, task: str, *, train: bool, train_idx=None):
    """Drop invalid rows for regression; train also drops distribution outliers.

    For validation/test pass the cleaned ``train_idx``: rows whose features also
    appear in train are dropped too (no feature-twin leakage).
    """

    if task != "regression":
        return idx
    from src.regression.cleaning import (
        get_domain_invalid_mask,
        get_train_outlier_mask,
        get_train_twin_mask,
    )

    bad = get_domain_invalid_mask(frame)
    if train:
        bad = bad | get_train_outlier_mask(frame)
    idx = idx[~bad.to_numpy()[idx]]
    if train_idx is not None:
        idx = idx[~get_train_twin_mask(frame, idx, train_idx)]
    return idx

def _resolve(root: Path, value: str) -> Path:
    """Resolve a config path relative to the project root when not absolute."""

    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def project_root() -> Path:
    """Return the repository root (two levels above this file)."""

    return Path(__file__).resolve().parents[2]


def load_data_and_split(config: dict[str, Any]) -> tuple[pd.DataFrame, Split]:
    """Load the H2 frame and the persisted shared split.

    The split file must already exist (created by ``python -m src.data.prepare``
    or ``python main.py analyze`` + prepare). Row counts must match.
    """

    root = project_root()
    data_path = _resolve(root, config["data"]["path"])
    split_path = _resolve(root, config["split"]["path"])

    if not split_path.exists():
        raise FileNotFoundError(
            f"Shared split not found: {split_path}. "
            "Create it first with: python -m src.data.prepare"
        )

    frame = load_h2(data_path)
    split = load_split(split_path)
    if len(frame) != split.n_rows:
        raise ValueError(
            f"H2 has {len(frame):,} rows but the split expects {split.n_rows:,}. "
            "Recreate the split with: python -m src.data.prepare"
        )
    return frame, split


def _xy(frame: pd.DataFrame, task: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return the feature frame and target series for a task."""

    contract = feature_contract(task)
    features = list(contract["features"])  # type: ignore[arg-type]
    target = str(contract["target"])

    if not features:
        raise ValueError(
            f"No feature contract registered for task {task!r}; "
            "a task owner must provide the feature list."
        )
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError(f"H2 is missing contracted features: {missing}")
    if target not in frame.columns:
        raise ValueError(f"H2 is missing the target column {target!r}")

    X = frame.loc[:, features]
    y = frame[target]
    return X, y


def get_train_validation_xy(
    frame: pd.DataFrame,
    split: Split,
    task: str,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Return (X_train, y_train, X_validation, y_validation). No test rows."""

    X, y = _xy(frame, task)

    tr = _clean_idx(frame, split.train_idx, task, train=True)
    va = _clean_idx(frame, split.validation_idx, task, train=False, train_idx=tr)
    return X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]


def get_test_xy(
    frame: pd.DataFrame,
    split: Split,
    task: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X_test, y_test). Only the evaluate command calls this."""

    X, y = _xy(frame, task)
    tr = _clean_idx(frame, split.train_idx, task, train=True)
    te = _clean_idx(frame, split.test_idx, task, train=False, train_idx=tr)
    return X.iloc[te], y.iloc[te]
