from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.split import (
    Split,
    assert_complete,
    assert_disjoint,
    load_split,
    make_split,
    save_split,
)


def test_default_split_sizes_and_coverage() -> None:
    split = make_split(1_000)
    assert split.train_size == 700
    assert split.validation_size == 150
    assert split.test_size == 150
    assert_disjoint(split)
    assert_complete(split)


def test_split_is_deterministic() -> None:
    first = make_split(1_000, seed=42)
    second = make_split(1_000, seed=42)
    other = make_split(1_000, seed=43)

    assert np.array_equal(first.train_idx, second.train_idx)
    assert np.array_equal(first.validation_idx, second.validation_idx)
    assert np.array_equal(first.test_idx, second.test_idx)
    assert not np.array_equal(first.train_idx, other.train_idx)


def test_save_load_round_trip(tmp_path: Path) -> None:
    split = make_split(1_000, seed=7)
    metadata_file = save_split(
        split,
        tmp_path / "split_seed7.npz",
        data_sha256="abc123",
        commit="deadbee",
    )
    loaded = load_split(tmp_path / "split_seed7.npz")

    assert np.array_equal(split.train_idx, loaded.train_idx)
    assert np.array_equal(split.validation_idx, loaded.validation_idx)
    assert np.array_equal(split.test_idx, loaded.test_idx)
    assert loaded.seed == 7
    assert loaded.strategy == "random"

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert metadata["data_sha256"] == "abc123"
    assert metadata["commit"] == "deadbee"
    assert metadata["train_size"] == 700
    assert metadata["validation_size"] == 150
    assert metadata["test_size"] == 150


def test_stratified_split_preserves_balance() -> None:
    labels = pd.Series([0] * 800 + [1] * 200)
    split = make_split(1_000, stratify=labels)

    for indices in (split.train_idx, split.validation_idx, split.test_idx):
        ratio = labels.iloc[indices].mean()
        assert abs(ratio - 0.2) < 0.03


def test_rejects_invalid_fractions() -> None:
    with pytest.raises(ValueError):
        make_split(
            100,
            train_fraction=0.8,
            validation_fraction=0.2,
            test_fraction=0.2,
        )
    with pytest.raises(ValueError):
        make_split(
            100,
            train_fraction=1.0,
            validation_fraction=0.0,
            test_fraction=0.0,
        )


def test_assert_disjoint_detects_overlap() -> None:
    bad = Split(
        train_idx=np.array([0, 1, 2]),
        validation_idx=np.array([2, 3]),
        test_idx=np.array([4]),
        seed=42,
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        n_rows=5,
    )
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint(bad)


def test_assert_complete_detects_gap() -> None:
    bad = Split(
        train_idx=np.array([0, 1]),
        validation_idx=np.array([2]),
        test_idx=np.array([4]),
        seed=42,
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        n_rows=5,
    )
    with pytest.raises(ValueError):
        assert_complete(bad)
