"""Run the M1 cancellation baseline on the shared train/validation split.

Usage: python -m src.classification.baseline
The held-out test rows are never loaded by this module.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import pandas as pd

from src.classification.classification import get_classification_models
from src.classification.evaluation import evaluate_classification_models
from src.classification.features import CATEGORICAL_FEATURES, FEATURES, TARGET
from src.data.load import load_h2
from src.data.split import load_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_baseline() -> tuple[pd.DataFrame, dict]:
    data = load_h2(PROJECT_ROOT / "data" / "H2.csv")
    split = load_split(PROJECT_ROOT / "artifacts" / "splits" / "split_seed42.npz")
    if len(data) != split.n_rows:
        raise ValueError("H2 row count does not match the persisted shared split")

    target = data[TARGET]
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("IsCanceled must contain only non-missing 0/1 labels")

    X = data.loc[:, FEATURES]
    y = target.astype("int8")
    X_train, X_validation = X.iloc[split.train_idx], X.iloc[split.validation_idx]
    y_train, y_validation = y.iloc[split.train_idx], y.iloc[split.validation_idx]

    print(f"H2: {len(data):,} rows; {len(FEATURES)} booking-time features")
    print("Target counts:", y.value_counts().sort_index().to_dict())
    print("Train/validation rows:", len(X_train), len(X_validation))
    print("Test rows are reserved for the final evaluation and are not used here.")

    fitted = {}
    fit_seconds = {}
    for name, pipeline in get_classification_models().items():
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds[name] = time.perf_counter() - start
        fitted[name] = pipeline
        print(f"Fitted {name} in {fit_seconds[name]:.1f}s")

    results, matrices = evaluate_classification_models(
        fitted, X_validation, y_validation
    )
    results.insert(1, "fit_seconds", results["model"].map(fit_seconds))

    out_dir = PROJECT_ROOT / "outputs" / "classification"
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "m1_validation_metrics.csv", index=False)

    missing = data.loc[:, FEATURES].isna().sum().to_dict()
    eda = {
        "target": TARGET,
        "rows": len(data),
        "feature_count": len(FEATURES),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "class_rates": {str(k): float(v) for k, v in y.value_counts(normalize=True).sort_index().items()},
        "feature_cardinality": {
            col: int(data[col].nunique(dropna=True)) for col in CATEGORICAL_FEATURES
        },
        "missing_feature_values": {key: int(value) for key, value in missing.items() if value},
        "split": split.to_dict(),
        "validation_confusion_matrices": matrices,
        "test_set_used": False,
    }
    (out_dir / "m1_eda_and_matrices.json").write_text(
        json.dumps(eda, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nValidation comparison (positive class: canceled=1):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved M1 results under {out_dir}")
    return results, eda


if __name__ == "__main__":
    run_baseline()
