"""Unified inference loader and artifact manager for saved pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..preprocessing.pipeline import engineer_features

DEFAULT_ARTIFACTS_DIR = Path("artifacts")


@dataclass
class UnifiedArtifactBundle:
    """Container holding loaded inference and analysis artifacts."""

    artifacts_dir: Path
    loaded_artifacts: dict[str, Any] = field(default_factory=dict)
    missing_names: list[str] = field(default_factory=list)

    @property
    def available_keys(self) -> list[str]:
        return sorted(self.loaded_artifacts.keys())

    def get(self, name: str) -> Any:
        if name not in self.loaded_artifacts:
            raise KeyError(
                f"Artifact {name!r} is not loaded. Available: {self.available_keys}"
            )
        return self.loaded_artifacts[name]


def save_artifact(
    obj: Any,
    name: str,
    *,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> Path:
    """Serialize a fitted preprocessor, transformer, or model artifact."""

    target_dir = Path(artifacts_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / f"{name}.joblib"
    joblib.dump(obj, file_path)
    return file_path


def load_artifacts(
    names: list[str] | tuple[str, ...] | None = None,
    *,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    strict: bool = False,
) -> UnifiedArtifactBundle:
    """Load saved ``.joblib`` artifacts without retraining."""

    base_dir = Path(artifacts_dir)
    if not base_dir.exists():
        if strict:
            raise FileNotFoundError(f"Artifacts directory not found: {base_dir}")
        return UnifiedArtifactBundle(artifacts_dir=base_dir)

    if names is None:
        files = sorted(base_dir.rglob("*.joblib"))
        requested = [p.stem for p in files]
    else:
        requested = list(names)

    loaded: dict[str, Any] = {}
    missing: list[str] = []

    for item in requested:
        candidate = base_dir / f"{item}.joblib"
        if not candidate.exists():
            matches = list(base_dir.rglob(f"{item}.joblib"))
            candidate = matches[0] if matches else candidate

        if candidate.exists():
            loaded[item] = joblib.load(candidate)
        else:
            missing.append(item)

    if strict and missing:
        raise FileNotFoundError(
            f"Missing required artifacts in {base_dir}: {missing}"
        )

    return UnifiedArtifactBundle(
        artifacts_dir=base_dir,
        loaded_artifacts=loaded,
        missing_names=missing,
    )


def predict_with_artifact(
    artifact: Any,
    records: pd.DataFrame | dict[str, Any] | list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    apply_feature_engineering: bool = True,
) -> np.ndarray:
    """Run inference or feature transformation on new booking records."""

    if isinstance(records, pd.DataFrame):
        frame = records.copy()
    elif isinstance(records, dict):
        frame = pd.DataFrame([records])
    elif isinstance(records, list):
        frame = pd.DataFrame(records)
    else:
        raise TypeError(
            "records must be a DataFrame, dict, or list of dicts"
        )

    if frame.empty:
        raise ValueError("Cannot run inference on empty input records")

    if apply_feature_engineering:
        frame = engineer_features(frame, config=config)

    if hasattr(artifact, "predict"):
        return np.asarray(artifact.predict(frame))

    if hasattr(artifact, "transform"):
        return np.asarray(artifact.transform(frame))

    raise TypeError(
        "Loaded artifact does not expose a .predict() or .transform() method"
    )
