"""Baseline vs tuned models on the validation set.

Run after the three `python main.py tune --task regression ...` commands.
Run:  python -m src.regression.experiments
Writes: results/experiments.csv (Member 5's logger)
"""

import time

import joblib
import yaml
from sklearn.base import clone

from src.app.dataio import get_train_validation_xy, load_data_and_split
from src.evaluation.logger import log_experiment
from src.evaluation.metrics import regression_metrics
from src.regression.models import get_regression_models

# Models that were tuned -> file saved by `main.py tune`
TUNED_FILES = {
    "Ridge": "artifacts/models/regression_ridge_tuned.joblib",
    "Random Forest": "artifacts/models/regression_random_forest_tuned.joblib",
    "Gradient Boosting": "artifacts/models/regression_gradient_boosting_tuned.joblib",
}


def run_one(name, stage, pipeline, X_train, y_train, X_val, y_val):
    """Train on train, score on validation, log and print the result."""
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    seconds = time.perf_counter() - start

    metrics = regression_metrics(y_val, pipeline.predict(X_val))
    log_experiment("regression", name, stage, metrics, seconds)
    print(f"{stage:8} {name:18} MAE {metrics['MAE']:6.2f}  RMSE {metrics['RMSE']:6.2f}  "
          f"R2 {metrics['R2']:.3f}  fit {seconds:5.1f}s")


def main():
    # utf-8-sig: config.yaml starts with an invisible BOM mark
    config = yaml.safe_load(open("config.yaml", encoding="utf-8-sig"))
    frame, split = load_data_and_split(config)
    X_train, y_train, X_val, y_val = get_train_validation_xy(frame, split, "regression")
    print(f"train {len(X_train):,} rows, validation {len(X_val):,} rows\n")

    # 1) baselines: default settings
    for name, pipeline in get_regression_models().items():
        run_one(name, "baseline", pipeline, X_train, y_train, X_val, y_val)

    # 2) tuned: same pipeline with the best settings found by `tune`.
    #    clone() copies those settings but forgets the training, so we can
    #    re-train here and measure the fit time fairly.
    for name, path in TUNED_FILES.items():
        pipeline = clone(joblib.load(path))
        run_one(name, "tuned", pipeline, X_train, y_train, X_val, y_val)


if __name__ == "__main__":
    main()
