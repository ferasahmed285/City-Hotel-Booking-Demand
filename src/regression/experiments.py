"""Baseline vs tuned comparison for ADR regression, logged with Member 5's logger.

Run:  python -m src.regression.experiments
"""

import json
import time

import yaml

from src.app.dataio import get_train_validation_xy, load_data_and_split
from src.evaluation.logger import log_experiment
from src.evaluation.metrics import regression_metrics
from src.regression.models import get_regression_models

TUNED_FILES = {
    "Ridge": "ridge",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
}


def type_cast(text):
    """Turn '200' into 200 and '0.1' into 0.1."""
    number = float(text)
    return int(number) if number.is_integer() else number


def _best_params(file_stem):
    """Read the winning settings that `main.py tune` saved in the sidecar."""
    with open(f"artifacts/models/regression_{file_stem}_tuned.json") as f:
        raw = json.load(f)["best_params"]
    return {k: (None if v == "None" else type_cast(v)) for k, v in raw.items()}


def run_one(name, pipeline, stage, X_train, y_train, X_val, y_val):
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    seconds = time.perf_counter() - start
    metrics = regression_metrics(y_val, pipeline.predict(X_val))
    log_experiment("regression", name, stage, metrics, seconds)
    print(f"{stage:8} {name:18} MAE {metrics['MAE']:6.2f}  RMSE {metrics['RMSE']:6.2f}  "
          f"R2 {metrics['R2']:.3f}  fit {seconds:5.1f}s")


def main():
    config = yaml.safe_load(open("config.yaml", encoding="utf-8-sig"))
    frame, split = load_data_and_split(config)
    X_train, y_train, X_val, y_val = get_train_validation_xy(frame, split, "regression")
    print(f"train {len(X_train):,} rows, validation {len(X_val):,} rows\n")

    for name, pipeline in get_regression_models().items():
        run_one(name, pipeline, "baseline", X_train, y_train, X_val, y_val)

    for name, stem in TUNED_FILES.items():
        pipeline = get_regression_models()[name].set_params(**_best_params(stem))
        run_one(name, pipeline, "tuned", X_train, y_train, X_val, y_val)


if __name__ == "__main__":
    main()