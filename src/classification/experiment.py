"""M2 tuning, validation comparison, and single-pass final test evaluation.

Commands from the project root:
    python -m src.classification.experiment tune
    python -m src.classification.experiment evaluate-test

The tuning command never reads test rows. The final-test command refuses to
overwrite an existing final result so it cannot be accidentally reused during
model selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.app.artifacts import artifact_name, save_trained_artifact
from src.classification.classification import get_classification_models, make_preprocessor
from src.classification.features import FEATURES, TARGET
from src.classification.tuning import get_tuning_plans
from src.data.load import file_sha256, load_h2
from src.data.split import load_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_PATH = PROJECT_ROOT / "artifacts" / "splits" / "split_seed42.npz"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "classification"
FINAL_TEST_PATH = OUTPUT_DIR / "m2_final_test_metrics.csv"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _load_data():
    frame = load_h2(PROJECT_ROOT / "data" / "H2.csv")
    split = load_split(SPLIT_PATH)
    if len(frame) != split.n_rows:
        raise ValueError("H2 row count does not match the persisted shared split")
    target = frame[TARGET]
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("IsCanceled must contain only non-missing 0/1 labels")
    return frame.loc[:, FEATURES], target.astype("int8"), split


def _stratified_subset(X, y, limit: int | None):
    if limit is None or len(X) <= limit:
        return X, y
    X_subset, _, y_subset, _ = train_test_split(
        X,
        y,
        train_size=limit,
        random_state=42,
        stratify=y,
    )
    return X_subset, y_subset


def _score(model, X, y) -> dict[str, Any]:
    prediction = model.predict(X)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
    else:
        scores = prediction
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _rbf_baseline() -> tuple[str, Pipeline]:
    estimator = Pipeline(
        steps=[
            ("preprocess", make_preprocessor()),
            ("classifier", SVC(kernel="rbf", cache_size=1000)),
        ]
    )
    return "RBF SVM", estimator


def run_tuning() -> pd.DataFrame:
    """Tune selected models by 3-fold F1 CV, then compare on validation."""

    app_test_path = (
        PROJECT_ROOT / "outputs" / "metrics" / "classification_test_metrics.csv"
    )
    if FINAL_TEST_PATH.exists() or app_test_path.exists():
        raise FileExistsError(
            f"Classification test results already exist at "
            f"{FINAL_TEST_PATH if FINAL_TEST_PATH.exists() else app_test_path}; "
            "do not tune after inspecting the test set."
        )

    X, y, split = _load_data()
    X_train, y_train = X.iloc[split.train_idx], y.iloc[split.train_idx]
    X_validation, y_validation = X.iloc[split.validation_idx], y.iloc[split.validation_idx]
    plans = get_tuning_plans()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    validation_rows: list[dict[str, Any]] = []
    cv_rows: list[dict[str, Any]] = []
    search_spaces: dict[str, Any] = {}
    baseline_estimators = list(get_classification_models().items())
    baseline_estimators.append(_rbf_baseline())

    print(f"Training rows: {len(X_train):,}; validation rows: {len(X_validation):,}")
    print("Test indices are not accessed by this tuning command.")

    for name, estimator in baseline_estimators:
        sample_limit = 4_000 if name == "RBF SVM" else None
        fit_X, fit_y = _stratified_subset(X_train, y_train, sample_limit)
        started = time.perf_counter()
        estimator.fit(fit_X, fit_y)
        fit_seconds = time.perf_counter() - started
        model_path = ARTIFACT_DIR / f"baseline_{_slug(name)}.joblib"
        joblib.dump(estimator, model_path)
        metrics = _score(estimator, X_validation, y_validation)
        validation_rows.append(
            {
                "stage": "baseline",
                "model": name,
                "fit_seconds": fit_seconds,
                "search_seconds": 0.0,
                "cv_f1": None,
                "best_params": "{}",
                "artifact": str(model_path.relative_to(PROJECT_ROOT)),
                **metrics,
            }
        )
        print(f"Baseline {name}: validation F1={metrics['f1']:.4f}")

    for plan in plans:
        search_X, search_y = _stratified_subset(
            X_train, y_train, plan.sample_limit
        )
        search_spaces[plan.name] = {
            "metric": "positive-class F1",
            "cv": "StratifiedKFold(n_splits=3, shuffle=True, random_state=42)",
            "sample_limit": plan.sample_limit,
            "refit_sample_limit": plan.refit_sample_limit,
            "n_iter": plan.n_iter,
            "parameters": plan.parameter_distributions,
        }
        search = RandomizedSearchCV(
            estimator=clone(plan.estimator),
            param_distributions=plan.parameter_distributions,
            n_iter=plan.n_iter,
            scoring="f1",
            cv=cv,
            random_state=42,
            n_jobs=1,
            refit=False,
            return_train_score=False,
            error_score="raise",
        )
        print(
            f"Tuning {plan.name} with {len(search_X):,} training rows, "
            f"{plan.n_iter} candidates x 3 CV folds..."
        )
        search_started = time.perf_counter()
        search.fit(search_X, search_y)
        search_seconds = time.perf_counter() - search_started

        final_X, final_y = _stratified_subset(
            X_train, y_train, plan.refit_sample_limit
        )
        tuned = clone(plan.estimator).set_params(**search.best_params_)
        fit_started = time.perf_counter()
        tuned.fit(final_X, final_y)
        fit_seconds = time.perf_counter() - fit_started
        model_path = ARTIFACT_DIR / f"tuned_{_slug(plan.name)}.joblib"
        joblib.dump(tuned, model_path)

        metrics = _score(tuned, X_validation, y_validation)
        validation_rows.append(
            {
                "stage": "tuned",
                "model": plan.name,
                "fit_seconds": fit_seconds,
                "search_seconds": search_seconds,
                "cv_f1": float(search.best_score_),
                "best_params": json.dumps(search.best_params_, sort_keys=True),
                "artifact": str(model_path.relative_to(PROJECT_ROOT)),
                **metrics,
            }
        )
        for idx, params in enumerate(search.cv_results_["params"]):
            cv_rows.append(
                {
                    "model": plan.name,
                    "candidate": idx + 1,
                    "mean_cv_f1": float(search.cv_results_["mean_test_score"][idx]),
                    "std_cv_f1": float(search.cv_results_["std_test_score"][idx]),
                    "rank": int(search.cv_results_["rank_test_score"][idx]),
                    "params": json.dumps(params, sort_keys=True),
                }
            )
        print(
            f"Tuned {plan.name}: CV F1={search.best_score_:.4f}; "
            f"validation F1={metrics['f1']:.4f}; params={search.best_params_}"
        )

    results = pd.DataFrame(validation_rows).sort_values(
        ["stage", "f1"], ascending=[True, False]
    )
    results.to_csv(OUTPUT_DIR / "m2_validation_comparison.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(OUTPUT_DIR / "m2_cv_results.csv", index=False)
    (OUTPUT_DIR / "m2_search_spaces.json").write_text(
        json.dumps(search_spaces, indent=2), encoding="utf-8"
    )
    tuning_dir = PROJECT_ROOT / "outputs" / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(tuning_dir / "classification_m2_cv.csv", index=False)
    results.to_csv(tuning_dir / "classification_m2_validation_comparison.csv", index=False)

    tuned_rows = results.loc[results["stage"] == "tuned"].sort_values(
        ["f1", "roc_auc"], ascending=False
    )
    selected = tuned_rows.iloc[0]
    selected_path = PROJECT_ROOT / selected["artifact"]
    selected_copy = ARTIFACT_DIR / "cancellation_model.joblib"
    joblib.dump(joblib.load(selected_path), selected_copy)
    app_artifact, app_sidecar = save_trained_artifact(
        joblib.load(selected_copy),
        task="classification",
        model=str(selected["model"]),
        artifacts_dir=PROJECT_ROOT / "artifacts",
        data_sha256=file_sha256(PROJECT_ROOT / "data" / "H2.csv"),
        split_seed=split.seed,
        tuned=True,
        extra={
            "selected": True,
            "selection_metric": "validation F1",
            "validation_f1": float(selected["f1"]),
            "validation_roc_auc": float(selected["roc_auc"]),
        },
    )
    selection = {
        "target": TARGET,
        "selected_model": selected["model"],
        "selection_metric": "validation F1 (tie-break: validation ROC-AUC)",
        "validation_f1": float(selected["f1"]),
        "validation_roc_auc": float(selected["roc_auc"]),
        "artifact": str(selected_copy.relative_to(PROJECT_ROOT)),
        "application_artifact": str(app_artifact.relative_to(PROJECT_ROOT)),
        "application_sidecar": str(app_sidecar.relative_to(PROJECT_ROOT)),
        "feature_columns": list(FEATURES),
        "decision_rule": "estimator.predict default decision rule",
        "test_evaluated": False,
    }
    (ARTIFACT_DIR / "selected_model.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    print("\nValidation comparison:")
    print(
        results[["stage", "model", "cv_f1", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]]
        .to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print(
        f"Selected by validation F1: {selection['selected_model']} "
        f"({selection['validation_f1']:.4f})"
    )
    print(f"Validation outputs: {OUTPUT_DIR}")
    print(f"Selected inference artifact: {selected_copy}")
    return results


def run_final_test() -> pd.DataFrame:
    """Evaluate every saved baseline/tuned model on test exactly once."""

    if FINAL_TEST_PATH.exists():
        raise FileExistsError(
            f"Final test results already exist at {FINAL_TEST_PATH}; "
            "the final test set is evaluated once."
        )
    app_metrics_path = (
        PROJECT_ROOT / "outputs" / "metrics" / "classification_test_metrics.csv"
    )
    if app_metrics_path.exists():
        raise FileExistsError(
            f"Existing application test metrics found at {app_metrics_path}; "
            "refusing to read the test set again."
        )
    manifest_path = OUTPUT_DIR / "m2_validation_comparison.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Run the tune command before final-test evaluation")

    X, y, split = _load_data()
    X_test, y_test = X.iloc[split.test_idx], y.iloc[split.test_idx]
    manifest = pd.read_csv(manifest_path)
    rows = []
    print(f"Evaluating the final test set once ({len(X_test):,} rows).")
    for record in manifest.to_dict(orient="records"):
        artifact = PROJECT_ROOT / record["artifact"]
        model = joblib.load(artifact)
        rows.append(
            {
                "stage": record["stage"],
                "model": record["model"],
                "artifact": record["artifact"],
                **_score(model, X_test, y_test),
            }
        )
        print(f"Evaluated {record['stage']} {record['model']}.")

    results = pd.DataFrame(rows).sort_values(["stage", "f1"], ascending=[True, False])
    results.to_csv(FINAL_TEST_PATH, index=False)
    app_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    app_results = results.copy()
    app_results["artifact"] = [
        artifact_name("classification", row.model, tuned=row.stage == "tuned")
        for row in app_results.itertuples()
    ]
    app_columns = [
        "artifact", "accuracy", "precision", "recall", "f1", "roc_auc",
        "average_precision", "tn", "fp", "fn", "tp",
    ]
    app_results[app_columns].to_csv(app_metrics_path, index=False)
    selected_path = ARTIFACT_DIR / "selected_model.json"
    selection = json.loads(selected_path.read_text(encoding="utf-8"))
    selection["test_evaluated"] = True
    selection["test_metrics_path"] = str(FINAL_TEST_PATH.relative_to(PROJECT_ROOT))
    selection["application_metrics_path"] = str(
        app_metrics_path.relative_to(PROJECT_ROOT)
    )
    selected_test = results.loc[
        (results["stage"] == "tuned") & (results["model"] == selection["selected_model"])
    ].iloc[0]
    selection["test_f1"] = float(selected_test["f1"])
    selection["test_roc_auc"] = float(selected_test["roc_auc"])
    selected_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print("\nFinal test comparison (do not use these scores for further tuning):")
    print(
        results[["stage", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]]
        .to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print(f"Saved final test metrics to {FINAL_TEST_PATH}")
    print(f"Application comparison metrics: {app_metrics_path}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="M2 classification experiments")
    parser.add_argument("command", choices=["tune", "evaluate-test"])
    args = parser.parse_args()
    if args.command == "tune":
        run_tuning()
    else:
        run_final_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
