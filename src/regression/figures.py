"""Figures for the ADR regression section of the report.

Run after tune + experiments (needs the saved tuned Gradient Boosting model).
Run:  python -m src.regression.figures
Writes 3 PNGs to docs/report/figures/
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save files only, no window
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from src.app.dataio import get_test_xy, get_train_validation_xy, load_data_and_split

OUT = Path("docs/report/figures")
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT / name}")


def eda_figure(X_train, y_train):
    """ADR by room type and by month, TRAINING rows only (test stays unseen)."""
    df = X_train.assign(ADR=y_train)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    rooms = sorted(df["ReservedRoomType"].astype(str).str.strip().unique())
    groups = [df.loc[df["ReservedRoomType"].astype(str).str.strip() == r, "ADR"] for r in rooms]
    axes[0].boxplot(groups, tick_labels=rooms, showfliers=False)
    axes[0].set_title("ADR by reserved room type (train)", fontweight="bold")
    axes[0].set_xlabel("Reserved room type")
    axes[0].set_ylabel("ADR (euro per night)")

    monthly = df.groupby("ArrivalDateMonth")["ADR"].mean().reindex(MONTHS)
    axes[1].bar([m[:3] for m in MONTHS], monthly.values, color="teal", edgecolor="black")
    axes[1].set_title("Mean ADR by arrival month (train)", fontweight="bold")
    axes[1].set_ylabel("Mean ADR (euro)")
    save(fig, "reg_eda_adr.png")


def tuning_figure():
    """Validation MAE before and after tuning, from results/experiments.csv."""
    log = pd.read_csv("results/experiments.csv")
    log = log[log["task"] == "regression"].drop_duplicates(["model", "stage"], keep="last")
    log["MAE"] = log["metrics"].apply(lambda m: json.loads(m)["MAE"])
    table = log.pivot(index="model", columns="stage", values="MAE")
    table = table.loc[["Linear Regression", "Ridge", "Random Forest", "Gradient Boosting"]]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    table[["baseline", "tuned"]].plot(kind="bar", ax=ax, color=["lightgray", "royalblue"],
                                      edgecolor="black", rot=0)
    ax.legend(title="")
    ax.set_title("Validation MAE: baseline vs tuned", fontweight="bold")
    ax.set_ylabel("MAE (euro)")
    ax.set_xlabel("")
    for bars, stage in zip(ax.containers, ["baseline", "tuned"]):
        # Linear Regression has no tuned version, so leave that label empty
        labels = [f"{v:.2f}" if pd.notna(v) else "" for v in table[stage]]
        ax.bar_label(bars, labels=labels, fontsize=8)
    save(fig, "reg_baseline_vs_tuned.png")


def test_figure(X_test, y_test):
    """Final model on the test set: predicted vs actual, and the errors."""
    model = joblib.load("artifacts/models/regression_gradient_boosting_tuned.joblib")
    pred = model.predict(X_test)
    errors = pred - y_test.to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].scatter(y_test, pred, s=4, alpha=0.3, color="royalblue")
    top = max(y_test.max(), pred.max())
    axes[0].plot([0, top], [0, top], color="red", linestyle="--", label="perfect prediction")
    axes[0].set_title("Tuned Gradient Boosting: predicted vs actual (test)", fontweight="bold")
    axes[0].set_xlabel("Actual ADR (euro)")
    axes[0].set_ylabel("Predicted ADR (euro)")
    axes[0].legend()

    axes[1].hist(errors, bins=80, range=(-80, 80), color="coral", edgecolor="black")
    axes[1].axvline(0, color="black")
    axes[1].set_title("Prediction error on test (predicted - actual)", fontweight="bold")
    axes[1].set_xlabel("Error (euro)")
    axes[1].set_ylabel("Number of bookings")
    save(fig, "reg_test_predictions.png")


def main():
    config = yaml.safe_load(open("config.yaml", encoding="utf-8-sig"))
    frame, split = load_data_and_split(config)
    X_train, y_train, _, _ = get_train_validation_xy(frame, split, "regression")
    X_test, y_test = get_test_xy(frame, split, "regression")

    eda_figure(X_train, y_train)
    tuning_figure()
    test_figure(X_test, y_test)


if __name__ == "__main__":
    main()
