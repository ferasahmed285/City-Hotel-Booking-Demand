"""Feature ablation for ADR regression: does each feature group help?

Uses the tuned Gradient Boosting settings and the validation set only.
Run:  python -m src.regression.ablation
"""

import csv
from pathlib import Path

import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src.app.dataio import get_train_validation_xy, load_data_and_split
from src.evaluation.metrics import regression_metrics
from src.preprocessing.pipeline import build_preprocessing_pipeline
from src.regression.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build(numeric, categorical):
    model = HistGradientBoostingRegressor(
        learning_rate=0.2, max_depth=None, max_iter=600, random_state=42
    )
    preprocess = build_preprocessing_pipeline(numeric, categorical, scale_numeric=False)
    return Pipeline([("preprocess", preprocess), ("regressor", model)])


def main():
    config = yaml.safe_load(open("config.yaml", encoding="utf-8-sig"))
    frame, split = load_data_and_split(config)
    # Extra candidate columns, all known when the booking is created.
    frame = frame.copy()
    frame["HasAgent"] = frame["Agent"].notna().astype(int)
    frame["AgentID"] = frame["Agent"].astype("string")

    num, cat = list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)
    without = lambda cols, drop: [c for c in cols if c not in drop]
    variants = {
        "all 23 features (final)": (num, cat),
        "- Agent": (num, without(cat, ["Agent"])),
        "- TotalOfSpecialRequests": (without(num, ["TotalOfSpecialRequests"]), cat),
        "- RequiredCarParkingSpaces": (without(num, ["RequiredCarParkingSpaces"]), cat),
        "- both requests columns": (
            without(num, ["TotalOfSpecialRequests", "RequiredCarParkingSpaces"]), cat),
        "+ HasAgent (yes/no)": (num + ["HasAgent"], cat),
    }

    # Row cleaning comes from the regression task; then we pick columns ourselves.
    X_train, y_train, X_val, y_val = get_train_validation_xy(frame, split, "regression")
    X_train, X_val = frame.loc[X_train.index], frame.loc[X_val.index]

    rows = []
    for label, (n, c) in variants.items():
        pipe = build(n, c).fit(X_train[n + c], y_train)
        m = regression_metrics(y_val, pipe.predict(X_val[n + c]))
        rows.append({"variant": label, **{k: round(v, 3) for k, v in m.items()}})
        print(f"{label:30} MAE {m['MAE']:6.2f}  RMSE {m['RMSE']:6.2f}  R2 {m['R2']:.3f}")

    out = Path("results/regression_ablation.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()