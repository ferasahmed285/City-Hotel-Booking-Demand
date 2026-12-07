"""Validation-only metrics for the preliminary classification comparison."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classification_models(trained_models, X_validation, y_validation):
    """Compare fitted models on validation rows; return metrics and matrices.

    This function is intentionally passed validation data by the M1 runner.
    It supports both probability-based estimators and SVM decision scores.
    """

    results = []
    matrices = {}
    for name, model in trained_models.items():
        prediction = model.predict(X_validation)
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(X_validation)[:, 1]
        elif hasattr(model, "decision_function"):
            score = model.decision_function(X_validation)
        else:
            score = prediction
        tn, fp, fn, tp = confusion_matrix(
            y_validation, prediction, labels=[0, 1]
        ).ravel()
        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_validation, prediction),
                "precision": precision_score(y_validation, prediction, zero_division=0),
                "recall": recall_score(y_validation, prediction, zero_division=0),
                "f1": f1_score(y_validation, prediction, zero_division=0),
                "roc_auc": roc_auc_score(y_validation, score),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
        matrices[name] = [[int(tn), int(fp)], [int(fn), int(tp)]]
    return pd.DataFrame(results).sort_values("f1", ascending=False), matrices


def get_best_model(trained_models, results_df):
    """Select a provisional model by validation F1; do not use test metrics."""

    name = results_df.iloc[0]["model"]
    return name, trained_models[name]
