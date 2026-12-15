"""Deterministic train/validation/test splitting for the H2 dataset.

A single split is shared by every task. Indices are persisted so training,
tuning, evaluation, and inference all refer to exactly the same rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_SEED = 42
DEFAULT_TRAIN_FRACTION = 0.70
DEFAULT_VALIDATION_FRACTION = 0.15
DEFAULT_TEST_FRACTION = 0.15


@dataclass(frozen=True)
class Split:
    """Container for disjoint train/validation/test row indices."""

    train_idx: np.ndarray
    validation_idx: np.ndarray
    test_idx: np.ndarray
    seed: int
    train_fraction: float
    validation_fraction: float
    test_fraction: float
    n_rows: int
    strategy: str = "random"

    @property
    def train_size(self) -> int:
        return int(self.train_idx.size)

    @property
    def validation_size(self) -> int:
        return int(self.validation_idx.size)

    @property
    def test_size(self) -> int:
        return int(self.test_idx.size)

    def to_dict(self) -> dict[str, Any]:
        """Return split metadata without the index arrays."""

        return {
            "seed": self.seed,
            "train_fraction": self.train_fraction,
            "validation_fraction": self.validation_fraction,
            "test_fraction": self.test_fraction,
            "n_rows": self.n_rows,
            "train_size": self.train_size,
            "validation_size": self.validation_size,
            "test_size": self.test_size,
            "strategy": self.strategy,
        }


def make_split(
    n_rows: int,
    *,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    stratify: pd.Series | np.ndarray | None = None,
    groups: pd.Series | np.ndarray | None = None,
) -> Split:
    """Create one deterministic split.

    The default is a 70/15/15 random split with seed 42. If ``stratify`` is
    supplied, the split preserves the class proportions of those labels. The
    indices are sorted before being returned, but their assignment is random.

    If ``groups`` is supplied, the split is *group-aware*: every row sharing a
    group label is assigned to the same part, so no group straddles
    train/validation/test. Passing one label per distinct booking (for example
    a full-row hash) keeps identical duplicate rows together and removes
    exact-duplicate leakage across the split. ``groups`` and ``stratify`` cannot
    be combined.
    """

    _validate_fractions(train_fraction, validation_fraction, test_fraction)
    if isinstance(n_rows, bool) or not isinstance(n_rows, (int, np.integer)):
        raise TypeError("n_rows must be an integer")
    if n_rows < 3:
        raise ValueError("n_rows must be at least 3")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if groups is not None and stratify is not None:
        raise ValueError("groups and stratify cannot be combined")

    if groups is not None:
        group_labels = np.asarray(groups)
        if group_labels.ndim != 1 or group_labels.shape[0] != n_rows:
            raise ValueError("groups must be a 1-D array-like of length n_rows")
        train_idx, validation_idx, test_idx = _grouped_indices(
            n_rows,
            train_fraction,
            validation_fraction,
            test_fraction,
            int(seed),
            group_labels,
        )
        strategy = "grouped"
    elif stratify is not None:
        labels = np.asarray(stratify)
        if labels.ndim != 1 or labels.shape[0] != n_rows:
            raise ValueError("stratify must be a 1-D array-like of length n_rows")
        if pd.isna(labels).any():
            raise ValueError("stratify labels must not contain missing values")
        train_idx, validation_idx, test_idx = _stratified_indices(
            n_rows,
            train_fraction,
            validation_fraction,
            test_fraction,
            int(seed),
            labels,
        )
        strategy = "stratified"
    else:
        rng = np.random.default_rng(int(seed))
        permutation = rng.permutation(n_rows)
        n_train = max(1, int(train_fraction * n_rows))
        n_validation = max(1, int(validation_fraction * n_rows))
        n_test = n_rows - n_train - n_validation
        if n_test < 1:
            raise ValueError(
                "Split fractions leave no rows for the test set; use a larger dataset"
            )
        train_idx = np.sort(permutation[:n_train])
        validation_idx = np.sort(permutation[n_train : n_train + n_validation])
        test_idx = np.sort(permutation[n_train + n_validation :])
        strategy = "random"

    split = Split(
        train_idx=np.asarray(train_idx, dtype=np.int64),
        validation_idx=np.asarray(validation_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
        seed=int(seed),
        train_fraction=float(train_fraction),
        validation_fraction=float(validation_fraction),
        test_fraction=float(test_fraction),
        n_rows=int(n_rows),
        strategy=strategy,
    )
    assert_disjoint(split)
    assert_complete(split)
    return split


def save_split(
    split: Split,
    path: str | Path,
    *,
    data_sha256: str,
    commit: str | None = None,
    metadata_path: str | Path | None = None,
) -> Path:
    """Save split indices as ``.npz`` and metadata as JSON.

    Returns the path to the metadata file.
    """

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            train_idx=split.train_idx,
            validation_idx=split.validation_idx,
            test_idx=split.test_idx,
            seed=np.array(split.seed),
            train_fraction=np.array(split.train_fraction),
            validation_fraction=np.array(split.validation_fraction),
            test_fraction=np.array(split.test_fraction),
            n_rows=np.array(split.n_rows),
            strategy=np.array(split.strategy),
        )

    metadata_file = (
        Path(metadata_path)
        if metadata_path is not None
        else output_path.with_suffix(".json")
    )
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "path": str(output_path),
        "seed": split.seed,
        "train_fraction": split.train_fraction,
        "validation_fraction": split.validation_fraction,
        "test_fraction": split.test_fraction,
        "n_rows": split.n_rows,
        "train_size": split.train_size,
        "validation_size": split.validation_size,
        "test_size": split.test_size,
        "strategy": split.strategy,
        "data_sha256": data_sha256,
        "commit": commit,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_file.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata_file


def load_split(path: str | Path) -> Split:
    """Load a saved split and verify that it is disjoint and complete."""

    split_path = Path(path)
    with np.load(split_path, allow_pickle=False) as data:
        split = Split(
            train_idx=np.asarray(data["train_idx"], dtype=np.int64),
            validation_idx=np.asarray(data["validation_idx"], dtype=np.int64),
            test_idx=np.asarray(data["test_idx"], dtype=np.int64),
            seed=int(data["seed"]),
            train_fraction=float(data["train_fraction"]),
            validation_fraction=float(data["validation_fraction"]),
            test_fraction=float(data["test_fraction"]),
            n_rows=int(data["n_rows"]),
            strategy=str(data["strategy"]),
        )

    assert_disjoint(split)
    assert_complete(split)
    return split


def assert_disjoint(split: Split) -> None:
    """Raise ValueError if any two split parts overlap or contain duplicates."""

    parts = {
        "train": np.asarray(split.train_idx),
        "validation": np.asarray(split.validation_idx),
        "test": np.asarray(split.test_idx),
    }
    for name, indices in parts.items():
        if indices.ndim != 1:
            raise ValueError(f"{name} indices must be one-dimensional")
        if indices.size and np.unique(indices).size != indices.size:
            raise ValueError(f"{name} indices contain duplicates")
        if indices.size and (indices.min() < 0 or indices.max() >= split.n_rows):
            raise ValueError(f"{name} indices are outside [0, {split.n_rows})")

    names = list(parts)
    for first in range(len(names)):
        for second in range(first + 1, len(names)):
            overlap = np.intersect1d(
                parts[names[first]],
                parts[names[second]],
                assume_unique=True,
            )
            if overlap.size:
                raise ValueError(
                    f"{names[first]} and {names[second]} overlap on "
                    f"{overlap.size} indices"
                )


def assert_complete(split: Split) -> None:
    """Raise ValueError unless the split covers every row exactly once."""

    combined = np.concatenate(
        [
            np.asarray(split.train_idx),
            np.asarray(split.validation_idx),
            np.asarray(split.test_idx),
        ]
    )
    if combined.size != split.n_rows:
        raise ValueError(
            f"Split covers {combined.size} rows but n_rows is {split.n_rows}"
        )
    if np.unique(combined).size != split.n_rows:
        raise ValueError("Split indices do not cover every row exactly once")
    if combined.min() < 0 or combined.max() >= split.n_rows:
        raise ValueError(f"Split indices are outside [0, {split.n_rows})")


def _validate_fractions(
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> None:
    for name, value in (
        ("train_fraction", train_fraction),
        ("validation_fraction", validation_fraction),
        ("test_fraction", test_fraction),
    ):
        if not 0 < float(value) < 1:
            raise ValueError(f"{name} must be strictly between 0 and 1")

    total = float(train_fraction) + float(validation_fraction) + float(test_fraction)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "train_fraction + validation_fraction + test_fraction must equal 1.0"
        )


def _grouped_indices(
    n_rows: int,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign whole groups to train/validation/test so none straddles a split.

    Distinct group labels are shuffled deterministically and partitioned by the
    fractions; every row is then placed in the part its group was assigned to.
    Because all rows sharing a label (for example all copies of a duplicate
    booking) carry the same group, they land together and cannot leak across
    the split.
    """

    unique_groups, inverse = np.unique(groups, return_inverse=True)
    n_groups = unique_groups.size
    if n_groups < 3:
        raise ValueError(
            f"grouped split needs at least 3 distinct groups, got {n_groups}"
        )

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_groups)
    n_train = max(1, int(train_fraction * n_groups))
    n_validation = max(1, int(validation_fraction * n_groups))
    if n_train + n_validation >= n_groups:
        raise ValueError(
            "Split fractions leave no groups for the test set; "
            "use more distinct groups or different fractions"
        )

    train_groups = permutation[:n_train]
    validation_groups = permutation[n_train : n_train + n_validation]
    test_groups = permutation[n_train + n_validation :]

    assignment = np.empty(n_groups, dtype=np.int8)
    assignment[train_groups] = 0
    assignment[validation_groups] = 1
    assignment[test_groups] = 2

    row_assignment = assignment[inverse]
    train_idx = np.sort(np.nonzero(row_assignment == 0)[0])
    validation_idx = np.sort(np.nonzero(row_assignment == 1)[0])
    test_idx = np.sort(np.nonzero(row_assignment == 2)[0])
    return train_idx, validation_idx, test_idx


def _stratified_indices(
    n_rows: int,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a two-stage stratified split with sklearn."""

    indices = np.arange(n_rows)
    train_idx, remaining_idx = train_test_split(
        indices,
        train_size=train_fraction,
        random_state=seed,
        stratify=labels,
    )

    remaining_labels = labels[remaining_idx]
    validation_share = validation_fraction / (validation_fraction + test_fraction)
    validation_idx, test_idx = train_test_split(
        remaining_idx,
        train_size=validation_share,
        random_state=seed,
        stratify=remaining_labels,
    )

    return (
        np.sort(train_idx),
        np.sort(validation_idx),
        np.sort(test_idx),
    )
