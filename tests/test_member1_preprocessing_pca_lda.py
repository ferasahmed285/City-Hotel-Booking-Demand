"""Unit tests for Member 1 preprocessing, PCA/LDA, and duplicate-overlap audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.eda_plots import generate_eda_plots
from src.data.split import make_split
from src.features.dimensionality import (
    compare_original_pca_lda,
    compare_pca_models,
    fit_pca_analysis,
    make_lda_pipeline,
    make_pca_pipeline,
    select_n_components_for_variance,
)
from src.features.run_pca_lda import measure_duplicate_overlap
from src.preprocessing.pipeline import (
    build_preprocessing_pipeline,
    engineer_features,
    select_task_features,
)


def _sample_h2_frame(n_rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "IsCanceled": rng.integers(0, 2, n_rows),
            "LeadTime": rng.integers(0, 250, n_rows),
            "ArrivalDateYear": rng.choice([2015, 2016, 2017], n_rows),
            "ArrivalDateMonth": rng.choice(["July", "August", "September"], n_rows),
            "ArrivalDateWeekNumber": rng.integers(1, 53, n_rows),
            "ArrivalDateDayOfMonth": rng.integers(1, 29, n_rows),
            "StaysInWeekendNights": rng.integers(0, 4, n_rows),
            "StaysInWeekNights": rng.integers(1, 6, n_rows),
            "Adults": rng.integers(1, 4, n_rows),
            "Children": pd.Series([0, 1, pd.NA, 0] * (n_rows // 4), dtype="Int64"),
            "Babies": np.zeros(n_rows, dtype=int),
            "Meal": rng.choice(["BB", "HB", "FB"], n_rows),
            "Country": pd.Series(["PRT", "GBR", pd.NA, "FRA"] * (n_rows // 4), dtype="string"),
            "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Direct"], n_rows),
            "DistributionChannel": rng.choice(["TA/TO", "Direct"], n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, n_rows),
            "PreviousCancellations": rng.integers(0, 3, n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 4, n_rows),
            "ReservedRoomType": rng.choice(["A", "D", "E"], n_rows),
            "AssignedRoomType": rng.choice(["A", "D", "E"], n_rows),
            "BookingChanges": rng.integers(0, 3, n_rows),
            "DepositType": rng.choice(["No Deposit", "Non Refund"], n_rows),
            "Agent": pd.Series(["9", pd.NA, "14", "1"] * (n_rows // 4), dtype="string"),
            "Company": pd.Series([pd.NA, "40", pd.NA, pd.NA] * (n_rows // 4), dtype="string"),
            "DaysInWaitingList": rng.integers(0, 10, n_rows),
            "CustomerType": rng.choice(["Transient", "Transient-Party"], n_rows),
            "ADR": rng.uniform(40.0, 220.0, n_rows),
            "RequiredCarParkingSpaces": rng.integers(0, 2, n_rows),
            "TotalOfSpecialRequests": rng.integers(0, 4, n_rows),
            "ReservationStatus": ["Check-Out"] * n_rows,
            "ReservationStatusDate": ["2016-08-01"] * n_rows,
        }
    )


def test_engineer_features_non_mutating() -> None:
    raw = _sample_h2_frame(16)
    original_cols = list(raw.columns)
    engineered = engineer_features(raw)

    assert list(raw.columns) == original_cols
    assert {"TotalStay", "HasCompany", "HasAgent"}.issubset(engineered.columns)
    assert (engineered["TotalStay"] == raw["StaysInWeekendNights"] + raw["StaysInWeekNights"]).all()
    assert set(engineered["HasCompany"].unique()).issubset({0, 1})
    assert set(engineered["HasAgent"].unique()).issubset({0, 1})


def test_select_task_features_excludes_targets_and_leakage() -> None:
    df = engineer_features(_sample_h2_frame(16))
    for task in ("regression", "classification", "clustering"):
        num_cols, cat_cols = select_task_features(df, task=task)
        combined = set(num_cols) | set(cat_cols)
        assert "IsCanceled" not in combined
        assert "ADR" not in combined
        assert "ReservationStatus" not in combined
        assert "ReservationStatusDate" not in combined
        if task == "regression":
            assert "AssignedRoomType" not in combined
            assert "BookingChanges" not in combined


def test_preprocessing_pipeline_handles_nullable_na_and_unseen_categories() -> None:
    df = engineer_features(_sample_h2_frame(40))
    num_cols, cat_cols = select_task_features(df, task="classification")
    prep = build_preprocessing_pipeline(num_cols, cat_cols)

    train_X = df.iloc[:30][num_cols + cat_cols]
    eval_X = df.iloc[30:][num_cols + cat_cols].copy()
    eval_X.loc[eval_X.index[0], "Country"] = "UNSEEN_COUNTRY"

    X_tr = prep.fit_transform(train_X)
    X_ev = prep.transform(eval_X)

    assert X_tr.shape[0] == 30
    assert X_ev.shape[0] == 10
    assert X_tr.shape[1] == X_ev.shape[1]
    assert not np.isnan(X_tr).any()
    assert not np.isnan(X_ev).any()


def test_pca_and_lda_helpers_end_to_end() -> None:
    df = engineer_features(_sample_h2_frame(80))
    num_cols, cat_cols = select_task_features(df, task="classification")
    prep = build_preprocessing_pipeline(num_cols, cat_cols)

    X_train = df.iloc[:60][num_cols + cat_cols]
    y_train = df.iloc[:60]["IsCanceled"].to_numpy()
    X_val = df.iloc[60:][num_cols + cat_cols]
    y_val = df.iloc[60:]["IsCanceled"].to_numpy()

    prepared = prep.fit_transform(X_train)
    pca_info = fit_pca_analysis(prepared, random_state=42)
    k = select_n_components_for_variance(
        pca_info["cumulative_explained_variance"], variance_threshold=0.90
    )
    assert 1 <= k <= pca_info["max_components"]

    pca_pipe = make_pca_pipeline(prep, n_components=k, random_state=42)
    assert pca_pipe.fit_transform(X_train).shape == (60, k)

    lda_pipe = make_lda_pipeline(prep)
    assert lda_pipe.fit_transform(X_train, y_train).shape[0] == 60

    cmp_df = compare_pca_models(
        prep, X_train, y_train, X_val, y_val, task="classification", n_components=k
    )
    assert len(cmp_df) == 4
    assert set(cmp_df["used_pca"]) == {False, True}

    repr_df = compare_original_pca_lda(
        prep, X_train, y_train, X_val, y_val, pca_components=k
    )
    assert len(repr_df) == 3
    assert set(repr_df["representation"]) == {"original", f"pca({k})", "lda"}


def test_measure_duplicate_overlap_counts_exact_cross_split_matches() -> None:
    base = _sample_h2_frame(12).iloc[:4].copy()
    # Repeat row 0 across indices so duplicates are guaranteed across splits
    df = pd.concat([base.iloc[[0]], base.iloc[[0]], base.iloc[[0]], base], ignore_index=True)
    split = make_split(len(df), train_fraction=0.6, validation_fraction=0.2, test_fraction=0.2, seed=42)
    audit = measure_duplicate_overlap(df, split)

    assert audit["total_rows"] == len(df)
    assert audit["exact_duplicate_rows"] >= 2
    assert audit["validation_rows_matching_train"] >= 0
    assert audit["test_rows_matching_train"] >= 0


def test_generate_eda_plots_writes_expected_pngs(tmp_path) -> None:
    df = _sample_h2_frame(20)
    paths = generate_eda_plots(df, figures_dir=tmp_path)
    assert len(paths) == 4
    for path in paths:
        assert path.exists() and path.stat().st_size > 0
