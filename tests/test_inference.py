"""Artifact round-trip and real-time prediction without retraining."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.app.artifacts import load_sidecar, save_trained_artifact
from src.inference.loader import (
    load_artifacts,
    predict_with_artifact,
    save_artifact,
)


def _fit_toy_pipeline() -> Pipeline:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"LeadTime": rng.integers(0, 300, 200).astype(float)})
    y = (X["LeadTime"] > 150).astype(int)
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])
    pipe.fit(X, y)
    return pipe


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    pipe = _fit_toy_pipeline()
    save_artifact(pipe, "toy", artifacts_dir=tmp_path)

    bundle = load_artifacts(["toy"], artifacts_dir=tmp_path, strict=True)
    loaded = bundle.get("toy")

    records = pd.DataFrame({"LeadTime": [10.0, 290.0]})
    preds = predict_with_artifact(loaded, records, apply_feature_engineering=False)
    assert preds.shape == (2,)
    assert preds[0] == 0 and preds[1] == 1


def test_sidecar_records_contract(tmp_path: Path) -> None:
    pipe = _fit_toy_pipeline()
    artifact_path, sidecar_path = save_trained_artifact(
        pipe,
        task="classification",
        model="Toy",
        artifacts_dir=tmp_path,
        data_sha256="deadbeef",
        split_seed=42,
    )
    assert artifact_path.exists() and sidecar_path.exists()
    sidecar = load_sidecar(artifact_path)
    assert sidecar["task"] == "classification"
    assert sidecar["target"] == "IsCanceled"
    assert sidecar["split_seed"] == 42
    assert "IsCanceled" not in sidecar["features"]


def test_predict_does_not_refit(tmp_path: Path) -> None:
    """Loading and predicting must not change the fitted estimator's state."""

    pipe = _fit_toy_pipeline()
    save_artifact(pipe, "toy", artifacts_dir=tmp_path)
    loaded = load_artifacts(["toy"], artifacts_dir=tmp_path, strict=True).get("toy")

    coef_before = loaded.named_steps["clf"].coef_.copy()
    predict_with_artifact(
        loaded, pd.DataFrame({"LeadTime": [5.0]}), apply_feature_engineering=False
    )
    np.testing.assert_array_equal(coef_before, loaded.named_steps["clf"].coef_)


def test_missing_artifact_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_artifacts(["nope"], artifacts_dir=tmp_path, strict=True)
