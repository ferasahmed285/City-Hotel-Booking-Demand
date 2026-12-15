"""Reproducible PCA, LDA, and duplicate-overlap runner for Member 1.

Usage:
    python -m src.features.run_pca_lda

Fits preprocessing, PCA, and LDA strictly on the shared training split
(``train_idx``) and compares feature representations on ``validation_idx``.
Held-out test rows are never used for model or component selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.load import load_h2
from src.data.split import Split, load_split
from src.features.dimensionality import (
    compare_original_pca_lda,
    compare_pca_models,
    fit_pca_analysis,
    make_lda_pipeline,
    make_pca_pipeline,
    select_n_components_for_variance,
)
from src.inference.loader import save_artifact
from src.preprocessing.pipeline import (
    build_preprocessing_pipeline,
    engineer_features,
    select_task_features,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def measure_duplicate_overlap(frame: pd.DataFrame, split: Split) -> dict[str, Any]:
    """Measure exact full-row duplicates and cross-split overlap using row hashes."""

    row_hashes = pd.util.hash_pandas_object(frame, index=False)
    train_hashes = row_hashes.iloc[split.train_idx]
    val_hashes = row_hashes.iloc[split.validation_idx]
    test_hashes = row_hashes.iloc[split.test_idx]

    train_set = set(train_hashes.tolist())
    val_set = set(val_hashes.tolist())

    val_in_train = int(val_hashes.isin(train_set).sum())
    test_in_train = int(test_hashes.isin(train_set).sum())
    test_in_val = int(test_hashes.isin(val_set).sum())

    return {
        "total_rows": int(len(frame)),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "train_size": int(split.train_size),
        "validation_size": int(split.validation_size),
        "test_size": int(split.test_size),
        "validation_rows_matching_train": val_in_train,
        "validation_overlap_rate_pct": round(100.0 * val_in_train / split.validation_size, 2),
        "test_rows_matching_train": test_in_train,
        "test_overlap_rate_pct": round(100.0 * test_in_train / split.test_size, 2),
        "test_rows_matching_validation": test_in_val,
    }


def _save_pca_scree_plot(
    explained_ratio: np.ndarray,
    cumulative_ratio: np.ndarray,
    n_components_95: int,
    output_path: Path,
) -> None:
    """Save scree and cumulative explained variance plot."""

    components = np.arange(1, len(explained_ratio) + 1)
    fig, ax1 = plt.subplots(figsize=(9, 5))

    ax1.bar(components, explained_ratio * 100.0, alpha=0.65, label="Individual Variance (%)")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Individual Explained Variance (%)")
    ax1.set_title("PCA Explained Variance Scree Plot (Training Split Only)")

    ax2 = ax1.twinx()
    ax2.plot(
        components,
        cumulative_ratio * 100.0,
        color="crimson",
        marker="o",
        markersize=3,
        linewidth=1.8,
        label="Cumulative Variance (%)",
    )
    ax2.axhline(95.0, color="darkgreen", linestyle="--", linewidth=1.2, label="95% Threshold")
    ax2.axvline(n_components_95, color="navy", linestyle=":", linewidth=1.4, label=f"k = {n_components_95}")
    ax2.set_ylabel("Cumulative Explained Variance (%)")
    ax2.set_ylim(0, 105)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center right", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _save_lda_separation_plot(
    lda_pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    output_path: Path,
) -> None:
    """Save 1D LDA projection histogram for validation class separation."""

    projected = np.asarray(lda_pipeline.transform(X_val)).ravel()
    y_arr = np.asarray(y_val, dtype=int)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(projected[y_arr == 0], bins=45, density=True, alpha=0.6, label="Not Canceled (0)")
    ax.hist(projected[y_arr == 1], bins=45, density=True, alpha=0.6, label="Canceled (1)")
    ax.set_xlabel("LDA Discriminant Component 1")
    ax.set_ylabel("Density")
    ax.set_title("LDA Validation Class Separation (IsCanceled)")
    ax.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_pca_lda_study(
    config: dict[str, Any],
    *,
    variance_threshold: float = 0.95,
    save_artifacts_flag: bool = True,
) -> dict[str, Any]:
    """Execute the Member 1 PCA, LDA, and duplicate-overlap study."""

    data_path = Path(config["data"]["path"])
    split_path = Path(config["split"]["path"])
    outputs_dir = Path(config.get("paths", {}).get("outputs", "outputs")) / "pca_lda"
    artifacts_dir = Path(config.get("paths", {}).get("artifacts", "artifacts"))
    seed = int(config.get("project", {}).get("seed", 42))

    outputs_dir.mkdir(parents=True, exist_ok=True)

    raw_frame = load_h2(data_path)
    split = load_split(split_path)
    if len(raw_frame) != split.n_rows:
        raise ValueError("H2 row count does not match persisted shared split")

    duplicate_audit = measure_duplicate_overlap(raw_frame, split)

    engineered = engineer_features(raw_frame, config=config)
    train_df = engineered.iloc[split.train_idx].copy()
    val_df = engineered.iloc[split.validation_idx].copy()

    reg_num, reg_cat = select_task_features(engineered, task="regression", config=config)
    reg_preprocessor = build_preprocessing_pipeline(reg_num, reg_cat, config=config)
    X_train_reg = train_df.loc[:, reg_num + reg_cat]
    X_val_reg = val_df.loc[:, reg_num + reg_cat]
    y_train_reg = train_df[config["data"]["regression_target"]].astype(float)
    y_val_reg = val_df[config["data"]["regression_target"]].astype(float)

    X_train_reg_prepared = reg_preprocessor.fit_transform(X_train_reg)
    pca_info = fit_pca_analysis(X_train_reg_prepared, random_state=seed)
    n_comp_95 = select_n_components_for_variance(
        pca_info["cumulative_explained_variance"],
        variance_threshold=variance_threshold,
    )
    retained_var = float(pca_info["cumulative_explained_variance"][n_comp_95 - 1])

    variance_df = pd.DataFrame(
        {
            "component": np.arange(1, pca_info["max_components"] + 1),
            "explained_variance_ratio": pca_info["explained_variance_ratio"],
            "cumulative_explained_variance": pca_info["cumulative_explained_variance"],
        }
    )
    variance_df.to_csv(outputs_dir / "pca_explained_variance.csv", index=False)
    _save_pca_scree_plot(
        pca_info["explained_variance_ratio"],
        pca_info["cumulative_explained_variance"],
        n_comp_95,
        outputs_dir / "pca_scree_plot.png",
    )

    reg_cmp = compare_pca_models(
        build_preprocessing_pipeline(reg_num, reg_cat, config=config),
        X_train_reg,
        y_train_reg,
        X_val_reg,
        y_val_reg,
        task="regression",
        n_components=n_comp_95,
        random_state=seed,
    )
    reg_cmp.to_csv(outputs_dir / "pca_regression_comparison.csv", index=False)

    clf_num, clf_cat = select_task_features(engineered, task="classification", config=config)
    X_train_clf = train_df.loc[:, clf_num + clf_cat]
    X_val_clf = val_df.loc[:, clf_num + clf_cat]
    y_train_clf = train_df[config["data"]["classification_target"]].astype(int)
    y_val_clf = val_df[config["data"]["classification_target"]].astype(int)

    clf_pca_cmp = compare_pca_models(
        build_preprocessing_pipeline(clf_num, clf_cat, config=config),
        X_train_clf,
        y_train_clf,
        X_val_clf,
        y_val_clf,
        task="classification",
        n_components=n_comp_95,
        random_state=seed,
    )
    clf_pca_cmp.to_csv(outputs_dir / "pca_classification_comparison.csv", index=False)

    repr_cmp = compare_original_pca_lda(
        build_preprocessing_pipeline(clf_num, clf_cat, config=config),
        X_train_clf,
        y_train_clf,
        X_val_clf,
        y_val_clf,
        classifier=LogisticRegression(max_iter=1000, random_state=seed),
        pca_components=n_comp_95,
        random_state=seed,
    )
    repr_cmp.to_csv(
        outputs_dir / "original_pca_lda_classification_comparison.csv",
        index=False,
    )

    lda_transformer_pipe = make_lda_pipeline(
        build_preprocessing_pipeline(clf_num, clf_cat, config=config)
    )
    lda_transformer_pipe.fit(X_train_clf, y_train_clf)
    _save_lda_separation_plot(
        lda_transformer_pipe,
        X_val_clf,
        y_val_clf,
        outputs_dir / "lda_separation_plot.png",
    )

    saved_artifacts: list[str] = []
    if save_artifacts_flag:
        pca_pipe = make_pca_pipeline(
            build_preprocessing_pipeline(reg_num, reg_cat, config=config),
            n_components=n_comp_95,
            random_state=seed,
        )
        pca_pipe.fit(X_train_reg)

        lda_clf_pipe = make_lda_pipeline(
            build_preprocessing_pipeline(clf_num, clf_cat, config=config),
            estimator=LogisticRegression(max_iter=1000, random_state=seed),
        )
        lda_clf_pipe.fit(X_train_clf, y_train_clf)

        saved_artifacts = [
            str(save_artifact(reg_preprocessor, "member1_preprocessor", artifacts_dir=artifacts_dir)),
            str(save_artifact(pca_pipe, "member1_pca_pipeline", artifacts_dir=artifacts_dir)),
            str(save_artifact(lda_clf_pipe, "member1_lda_pipeline", artifacts_dir=artifacts_dir)),
        ]

    summary = {
        "seed": seed,
        "test_set_used": False,
        "n_encoded_features_regression": int(pca_info["n_features_in"]),
        "variance_threshold": variance_threshold,
        "n_components_selected": int(n_comp_95),
        "cumulative_explained_variance_at_k": round(retained_var, 6),
        "duplicate_overlap_audit": duplicate_audit,
        "pca_regression_comparison": reg_cmp.to_dict(orient="records"),
        "pca_classification_comparison": clf_pca_cmp.to_dict(orient="records"),
        "original_pca_lda_comparison": repr_cmp.to_dict(orient="records"),
        "saved_artifacts": saved_artifacts,
    }
    (outputs_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Member 1 PCA, LDA, and duplicate-overlap analysis on the shared split."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--variance-threshold",
        type=float,
        default=0.95,
        help="Cumulative explained variance threshold for PCA component selection.",
    )
    parser.add_argument(
        "--no-save-artifacts",
        action="store_true",
        help="Skip rewriting joblib artifacts under artifacts/.",
    )
    args = parser.parse_args(argv)

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    summary = run_pca_lda_study(
        config,
        variance_threshold=args.variance_threshold,
        save_artifacts_flag=not args.no_save_artifacts,
    )
    print(
        f"PCA: {summary['n_components_selected']} components out of "
        f"{summary['n_encoded_features_regression']} features "
        f"({summary['cumulative_explained_variance_at_k'] * 100:.2f}% variance)"
    )
    dup = summary["duplicate_overlap_audit"]
    print(
        f"Duplicates: {dup['exact_duplicate_rows']:,} exact rows; "
        f"val-in-train={dup['validation_rows_matching_train']:,}/{dup['validation_size']:,}, "
        f"test-in-train={dup['test_rows_matching_train']:,}/{dup['test_size']:,}"
    )
    print("Outputs written under outputs/pca_lda/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
