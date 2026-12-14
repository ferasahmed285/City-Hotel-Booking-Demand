"""Bounded hyperparameter searches for the M2 cancellation models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.classification.classification import get_classification_models, make_preprocessor


@dataclass(frozen=True)
class TuningPlan:
    """Estimator, search space, search sample limit, and randomized budget."""

    name: str
    estimator: Pipeline
    parameter_distributions: dict[str, list[Any]]
    sample_limit: int | None
    refit_sample_limit: int | None
    n_iter: int


def get_tuning_plans() -> list[TuningPlan]:
    """Return reproducible searches; kernel SVM uses a documented subset."""

    baselines = get_classification_models()
    return [
        TuningPlan(
            name="KNN",
            estimator=baselines["KNN"],
            parameter_distributions={
                "classifier__n_neighbors": [3, 5, 9, 15],
                "classifier__weights": ["uniform", "distance"],
            },
            sample_limit=10_000,
            refit_sample_limit=None,
            n_iter=6,
        ),
        TuningPlan(
            name="Random Forest",
            estimator=baselines["Random Forest"],
            parameter_distributions={
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 20],
                "classifier__min_samples_leaf": [1, 3],
                "classifier__max_features": ["sqrt", 0.7],
            },
            sample_limit=None,
            refit_sample_limit=None,
            n_iter=4,
        ),
        TuningPlan(
            name="Linear SVM",
            estimator=baselines["Linear SVM"],
            parameter_distributions={
                "classifier__C": [0.05, 0.2, 1.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
            sample_limit=None,
            refit_sample_limit=None,
            n_iter=6,
        ),
        TuningPlan(
            name="RBF SVM",
            estimator=Pipeline(
                steps=[
                    ("preprocess", make_preprocessor()),
                    ("classifier", SVC(kernel="rbf", cache_size=1000)),
                ]
            ),
            parameter_distributions={
                "classifier__C": [0.5, 1.0, 5.0],
                "classifier__gamma": ["scale", 0.01, 0.001],
                "classifier__class_weight": [None, "balanced"],
            },
            sample_limit=4_000,
            refit_sample_limit=4_000,
            n_iter=4,
        ),
    ]
