"""Reproducible exploratory data analysis (EDA) plots for City Hotel (H2).

Usage:
    python -m src.analysis.eda_plots

Loads ``data/H2.csv`` via :func:`src.data.load.load_h2` (read-only) and writes
PNG figures under ``outputs/figures/`` (configured by ``paths.figures``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml

from src.data.load import load_h2

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def generate_eda_plots(
    frame: pd.DataFrame,
    figures_dir: str | Path = "outputs/figures",
) -> list[Path]:
    """Generate core exploratory figures for H2 and return saved paths."""

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Target distributions (IsCanceled + ADR)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cancel_counts = frame["IsCanceled"].dropna().astype(int).value_counts().sort_index()
    labels = [f"{k} ({'Not Canceled' if k == 0 else 'Canceled'})" for k in cancel_counts.index]
    axes[0].bar(labels, cancel_counts.values, color=["steelblue", "coral"])
    axes[0].set_title("Classification Target: IsCanceled Balance")
    axes[0].set_ylabel("Number of Bookings")
    for idx, val in enumerate(cancel_counts.values):
        pct = 100.0 * val / max(1, int(cancel_counts.sum()))
        axes[0].text(idx, val, f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)

    adr = pd.to_numeric(frame["ADR"], errors="coerce").dropna()
    adr_display = adr[(adr >= 0) & (adr <= 500)]
    axes[1].hist(adr_display, bins=40, color="teal", alpha=0.8)
    axes[1].set_title("Regression Target: ADR Distribution (0-500 EUR)")
    axes[1].set_xlabel("ADR (EUR)")
    axes[1].set_ylabel("Count")
    outliers_over_500 = int((adr > 500).sum())
    if outliers_over_500:
        axes[1].annotate(
            f"{outliers_over_500} row(s) > 500 (max={adr.max():.0f})",
            xy=(0.98, 0.92),
            xycoords="axes fraction",
            ha="right",
            fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.7},
        )
    fig.tight_layout()
    target_path = out_dir / "eda_target_distributions.png"
    fig.savefig(target_path, dpi=200)
    plt.close(fig)
    saved.append(target_path)

    # 2. Missing values after sentinel normalization
    missing_counts = frame.isna().sum()
    missing_nonzero = missing_counts[missing_counts > 0].sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    if len(missing_nonzero):
        ax.barh(missing_nonzero.index.astype(str), missing_nonzero.values, color="slateblue")
        for idx, val in enumerate(missing_nonzero.values):
            pct = 100.0 * val / max(1, len(frame))
            ax.text(val, idx, f" {val:,} ({pct:.2f}%)", va="center", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center")
    ax.set_title("Missing Values After Sentinel Normalization (NULL / NA / Blank)")
    ax.set_xlabel("Missing Row Count")
    fig.tight_layout()
    missing_path = out_dir / "eda_missing_values.png"
    fig.savefig(missing_path, dpi=200)
    plt.close(fig)
    saved.append(missing_path)

    # 3. Skewed numerical variables (LeadTime and TotalStay)
    lead = pd.to_numeric(frame["LeadTime"], errors="coerce").dropna()
    stay = (
        pd.to_numeric(frame["StaysInWeekendNights"], errors="coerce").fillna(0)
        + pd.to_numeric(frame["StaysInWeekNights"], errors="coerce").fillna(0)
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(lead, bins=40, color="darkorange", alpha=0.8)
    axes[0].set_title(f"LeadTime Distribution (skew={lead.skew():.2f})")
    axes[0].set_xlabel("Days Between Booking and Arrival")
    axes[0].set_ylabel("Count")

    axes[1].hist(stay.clip(upper=20), bins=21, color="seagreen", alpha=0.8)
    axes[1].set_title(f"TotalStay Nights (clipped at 20; raw skew={stay.skew():.2f})")
    axes[1].set_xlabel("Total Stay Nights")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    skew_path = out_dir / "eda_leadtime_and_stay_skew.png"
    fig.savefig(skew_path, dpi=200)
    plt.close(fig)
    saved.append(skew_path)

    # 4. Key booking-time categoricals vs cancellation rate
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, col in zip(axes, ("MarketSegment", "DepositType")):
        grouped = (
            frame.assign(_y=pd.to_numeric(frame["IsCanceled"], errors="coerce"))
            .dropna(subset=[col, "_y"])
            .groupby(col)["_y"]
            .agg(["count", "mean"])
            .sort_values("count", ascending=False)
            .head(8)
        )
        ax.bar(grouped.index.astype(str), grouped["mean"] * 100.0, color="steelblue")
        ax.set_title(f"Cancellation Rate by {col}")
        ax.set_ylabel("Cancellation Rate (%)")
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    cat_path = out_dir / "eda_key_categoricals.png"
    fig.savefig(cat_path, dpi=200)
    plt.close(fig)
    saved.append(cat_path)

    return saved


def run_eda_plots(config: dict[str, Any]) -> list[Path]:
    """Load H2 using config and write EDA plots."""

    data_path = Path(config["data"]["path"])
    figures_dir = Path(config.get("paths", {}).get("figures", "outputs/figures"))
    frame = load_h2(data_path)
    return generate_eda_plots(frame, figures_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate exploratory data analysis plots for H2."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args(argv)

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    paths = run_eda_plots(config)
    for path in paths:
        print(f"Saved EDA plot: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
