"""Leakage controls Member 6 enforces mechanically (MEMBER6.md section 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.app.dataio import get_test_xy, get_train_validation_xy
from src.app.registry import feature_contract
from src.data.split import make_split

FORBIDDEN = {"IsCanceled", "ReservationStatus", "ReservationStatusDate"}


def _frame(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    cols = {c: rng.integers(0, 5, n) for c in feature_contract("classification")["numeric"]}
    for c in feature_contract("classification")["categorical"]:
        cols[c] = rng.choice(["a", "b", "c"], n)
    cols["IsCanceled"] = rng.integers(0, 2, n)
    cols["ADR"] = rng.random(n) * 100
    return pd.DataFrame(cols)


def test_classification_features_exclude_target_and_status() -> None:
    features = set(feature_contract("classification")["features"])
    assert not (features & FORBIDDEN), "classification features must not leak the target"


def test_train_and_validation_never_touch_test_indices() -> None:
    frame = _frame()
    split = make_split(len(frame))
    X_train, _, X_val, _ = get_train_validation_xy(frame, split, "classification")
    train_val_positions = set(split.train_idx.tolist()) | set(split.validation_idx.tolist())
    test_positions = set(split.test_idx.tolist())
    assert not (train_val_positions & test_positions)
    assert len(X_train) == split.train_size
    assert len(X_val) == split.validation_size


def test_test_split_is_only_returned_by_get_test_xy() -> None:
    frame = _frame()
    split = make_split(len(frame))
    X_test, _ = get_test_xy(frame, split, "classification")
    assert len(X_test) == split.test_size


def test_unknown_task_rejected() -> None:
    with pytest.raises(ValueError):
        feature_contract("unsupervised_magic")
