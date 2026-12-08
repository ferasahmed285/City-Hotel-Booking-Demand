"""Model registry mapping task/model names to task-owner implementations.

Member 6 owns the dispatch table, not the models. Each entry points at a
callable supplied by a task owner that returns an *unfitted* scikit-learn
estimator or pipeline. The feature contract for each task also comes from the
task owners (classification: Member 3's ``features`` module).

Regression (target ``ADR``) has no task owner yet, so its model table is empty.
Requesting a regression model raises a clear error that lists what is
available, rather than inventing a model Member 6 does not own.
"""

from __future__ import annotations

from typing import Callable

from sklearn.base import BaseEstimator

from src.classification.classification import get_classification_models
from src.classification.features import (
    CATEGORICAL_FEATURES as CLF_CATEGORICAL,
    FEATURES as CLF_FEATURES,
    NUMERIC_FEATURES as CLF_NUMERIC,
    TARGET as CLF_TARGET,
)

TASKS: tuple[str, ...] = ("classification", "regression")


class ModelNotRegisteredError(ValueError):
    """Raised when a requested task/model pair has no registered owner."""


def _classification_model_factories() -> dict[str, Callable[[], BaseEstimator]]:
    """Return name -> factory for Member 3's baseline classifiers.

    ``get_classification_models`` builds fresh unfitted pipelines each call, so
    binding the name is enough to get an independent, unfitted estimator.
    """

    names = tuple(get_classification_models().keys())
    return {name: (lambda n=name: get_classification_models()[n]) for name in names}


# task -> {model_name: factory returning an unfitted estimator/pipeline}
_MODEL_FACTORIES: dict[str, dict[str, Callable[[], BaseEstimator]]] = {
    "classification": _classification_model_factories(),
    # No regression model owner yet. A task owner adds factories here.
    "regression": {},
}

# task -> (numeric_features, categorical_features, all_features, target)
_FEATURE_CONTRACT: dict[str, dict[str, object]] = {
    "classification": {
        "numeric": tuple(CLF_NUMERIC),
        "categorical": tuple(CLF_CATEGORICAL),
        "features": tuple(CLF_FEATURES),
        "target": CLF_TARGET,
    },
    "regression": {
        "numeric": (),
        "categorical": (),
        "features": (),
        "target": "ADR",
    },
}


def normalize_task(task: str) -> str:
    """Validate and normalize a task name."""

    name = task.strip().lower()
    if name not in TASKS:
        raise ValueError(
            f"Unknown task {task!r}. Choose one of: {', '.join(TASKS)}."
        )
    return name


def available_models(task: str) -> list[str]:
    """Return the registered model names for a task (possibly empty)."""

    return sorted(_MODEL_FACTORIES[normalize_task(task)].keys())


def feature_contract(task: str) -> dict[str, object]:
    """Return the feature/target contract for a task."""

    return _FEATURE_CONTRACT[normalize_task(task)]


def build_model(task: str, model: str) -> BaseEstimator:
    """Return a fresh unfitted estimator for ``task``/``model``.

    Raises
    ------
    ModelNotRegisteredError
        If the task has no registered model by that name. The message lists the
        available models so the caller (and the user) can self-correct.
    """

    task_name = normalize_task(task)
    factories = _MODEL_FACTORIES[task_name]
    if model not in factories:
        options = ", ".join(sorted(factories)) if factories else "(none registered yet)"
        raise ModelNotRegisteredError(
            f"No {task_name} model named {model!r}. Available: {options}."
        )
    return factories[model]()
