"""Model registry mapping task/model names to task-owner implementations.

Member 6 owns the dispatch table, not the models. Each entry points at a
callable supplied by a task owner that returns an *unfitted* scikit-learn
estimator or pipeline. The feature contract for each task also comes from the
task owners (classification: Member 3's ``features`` module).
"""

from __future__ import annotations

import re
from typing import Callable

from sklearn.base import BaseEstimator

from src.classification.classification import get_classification_models
from src.classification.features import (
    CATEGORICAL_FEATURES as CLF_CATEGORICAL,
    FEATURES as CLF_FEATURES,
    NUMERIC_FEATURES as CLF_NUMERIC,
    TARGET as CLF_TARGET,
)
from src.regression.features import (
    CATEGORICAL_FEATURES as REG_CATEGORICAL,
    FEATURES as REG_FEATURES,
    NUMERIC_FEATURES as REG_NUMERIC,
    TARGET as REG_TARGET,
)
from src.regression.models import get_regression_models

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


def _regression_model_factories() -> dict[str, Callable[[], BaseEstimator]]:
    """Return name -> factory for Member 2's regression pipelines."""

    names = tuple(get_regression_models().keys())
    return {name: (lambda n=name: get_regression_models()[n]) for name in names}


# task -> {model_name: factory returning an unfitted estimator/pipeline}
_MODEL_FACTORIES: dict[str, dict[str, Callable[[], BaseEstimator]]] = {
    "classification": _classification_model_factories(),
    "regression": _regression_model_factories(),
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
        "numeric": tuple(REG_NUMERIC),
        "categorical": tuple(REG_CATEGORICAL),
        "features": tuple(REG_FEATURES),
        "target": REG_TARGET,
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


def _norm_model_key(name: str) -> str:
    return re.sub(r"[\s_-]+", " ", name.strip()).casefold()


def resolve_model_name(task: str, model: str) -> str:
    """Resolve ``model`` (case/separator-insensitive) to its registered name.

    Raises
    ------
    ModelNotRegisteredError
        If the task has no registered model matching ``model``.
    """

    task_name = normalize_task(task)
    factories = _MODEL_FACTORIES[task_name]
    if model in factories:
        return model
    wanted = _norm_model_key(model)
    for registered in factories:
        if _norm_model_key(registered) == wanted:
            return registered
    options = ", ".join(sorted(factories)) if factories else "(none registered yet)"
    raise ModelNotRegisteredError(
        f"No {task_name} model named {model!r}. Available: {options}."
    )


def build_model(task: str, model: str) -> BaseEstimator:
    """Return a fresh unfitted estimator for ``task``/``model``.

    Raises
    ------
    ModelNotRegisteredError
        If the task has no registered model by that name. The message lists the
        available models so the caller (and the user) can self-correct.
    """

    task_name = normalize_task(task)
    canonical = resolve_model_name(task_name, model)
    return _MODEL_FACTORIES[task_name][canonical]()
