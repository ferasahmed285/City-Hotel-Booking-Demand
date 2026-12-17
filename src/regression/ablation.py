"""Feature ablation: does each feature group really help?

Train the final model (tuned Gradient Boosting) with one feature group
removed or added, and compare validation scores.
Run:  python -m src.regression.ablation
Writes: results/regression_ablation.csv
"""

import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src.app.dataio import get_train_validation_xy, load_data_and_split
from src.evaluation.metrics import regression_metrics
from src.preprocessing.pipeline import build_preprocessing_pipeline
from src.regression.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build(numeric, categorical):
    """Tuned Gradient Boosting (best settings from `main.py tune`) on chosen columns."""
    model = HistGradientBoostingRegressor(
        learning_rate=0.2, max_depth=None, max_iter=600, random_state=42
    )
    preprocess = build_preprocessing_pipeline(numeric, categorical, scale_numeric=False)
    return Pipeline([("preprocess", preprocess), ("regressor", model)])


def drop(columns, to_remove):
    """Return the list without the given columns."""
    return [c for c in columns if c not in to_remove]


def main():
    config = yaml.safe_load(open("config.yaml", encoding="utf-8-sig"))
    frame, split = load_data_and_split(config)
    frame = frame.copy()
    frame["HasAgent"] = frame["Agent"].notna().astype(int)  # extra test column: 1 if an agent was used

    num, cat = list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)
    requests = ["TotalOfSpecialRequests", "RequiredCarParkingSpaces"]
    variants = {
        "all 23 features (final)": (num, cat),
        "- Agent": (num, drop(cat, ["Agent"])),
        "- TotalOfSpecialRequests": (drop(num, ["TotalOfSpecialRequests"]), cat),
        "- RequiredCarParkingSpaces": (drop(num, ["RequiredCarParkingSpaces"]), cat),
        "- both requests columns": (drop(num, requests), cat),
        "+ HasAgent (yes/no)": (num + ["HasAgent"], cat),
    }

    # Use the cleaned train/validation rows, but take every column from `frame`
    # so the extra HasAgent column is available.
    X_train, y_train, X_val, y_val = get_train_validation_xy(frame, split, "regression")
    X_train, X_val = frame.loc[X_train.index], frame.loc[X_val.index]

    rows = []
    for label, (n, c) in variants.items():
        pipe = build(n, c).fit(X_train[n + c], y_train)
        m = regression_metrics(y_val, pipe.predict(X_val[n + c]))
        rows.append({"variant": label, **{k: round(v, 3) for k, v in m.items()}})
        print(f"{label:30} MAE {m['MAE']:6.2f}  RMSE {m['RMSE']:6.2f}  R2 {m['R2']:.3f}")

    pd.DataFrame(rows).to_csv("results/regression_ablation.csv", index=False)
    print("\nSaved results/regression_ablation.csv")


if __name__ == "__main__":
    main()
