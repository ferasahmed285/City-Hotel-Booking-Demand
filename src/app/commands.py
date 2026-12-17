"""CLI command handlers for train, tune, evaluate, predict, and cluster.

``main.py`` parses arguments and calls these handlers. All ML logic lives in
the task modules (Members 1-5); these handlers only dispatch, slice the shared
split, save/load artifacts, and format output. Inference never calls ``fit``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from src.app.artifacts import (
    artifact_name,
    load_sidecar,
    save_trained_artifact,
)
from src.app.dataio import (
    get_test_xy,
    get_train_validation_xy,
    load_data_and_split,
    project_root,
)
from src.app.registry import (
    ModelNotRegisteredError,
    available_models,
    build_model,
    feature_contract,
    normalize_task,
    resolve_model_name,
)
from src.data.load import file_sha256
from src.inference.loader import load_artifacts, predict_with_artifact


def _resolve(value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else project_root() / candidate


def _artifacts_dir(config: dict[str, Any]) -> Path:
    return _resolve(config.get("paths", {}).get("artifacts", "artifacts"))


def _data_sha256(config: dict[str, Any]) -> str:
    return file_sha256(_resolve(config["data"]["path"]))


def _err(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
def run_train(config: dict[str, Any], *, task: str, model: str) -> int:
    """Fit a registered model on the train split and save the artifact."""

    try:
        task_name = normalize_task(task)
        model = resolve_model_name(task_name, model)
        pipeline = build_model(task_name, model)
    except ModelNotRegisteredError as exc:
        return _err(str(exc))
    except ValueError as exc:
        return _err(str(exc))

    frame, split = load_data_and_split(config)
    X_train, y_train, _, _ = get_train_validation_xy(frame, split, task_name)

    print(f"Training {model} ({task_name}) on {len(X_train):,} train rows...")
    pipeline.fit(X_train, y_train)

    artifact_path, sidecar_path = save_trained_artifact(
        pipeline,
        task=task_name,
        model=model,
        artifacts_dir=_artifacts_dir(config),
        data_sha256=_data_sha256(config),
        split_seed=split.seed,
    )
    print(f"Saved model:   {artifact_path}")
    print(f"Saved sidecar: {sidecar_path}")
    print("Done. Test rows were not used (reserved for evaluate).")
    return 0


# --------------------------------------------------------------------------- #
# tune
# --------------------------------------------------------------------------- #
def run_tune(config: dict[str, Any], *, task: str, model: str) -> int:
    """Tune a registered model on train/validation only and save the best."""

    try:
        task_name = normalize_task(task)
    except ValueError as exc:
        return _err(str(exc))

    if model.strip().lower() != "all":
        try:
            model = resolve_model_name(task_name, model)
        except ModelNotRegisteredError as exc:
            return _err(str(exc))

    if task_name == "classification":
        output_root = _resolve(config.get("paths", {}).get("outputs", "outputs"))
        metrics_root = _resolve(
            config.get("paths", {}).get("metrics", "outputs/metrics")
        )
        final_test = (
            output_root / "classification" / "m2_final_test_metrics.csv"
        )
        app_test = metrics_root / "classification_test_metrics.csv"
        if final_test.exists() or app_test.exists():
            return _err(
                "Classification test metrics already exist; tuning is locked "
                "to protect the final test set."
            )
        if model.strip().lower() == "all":
            try:
                from src.classification.experiment import run_tuning

                run_tuning()
            except (FileExistsError, FileNotFoundError, ValueError) as exc:
                return _err(str(exc))
            return 0

    try:
        model = resolve_model_name(task_name, model)
        pipeline = build_model(task_name, model)
    except ModelNotRegisteredError as exc:
        return _err(str(exc))

    from src.tuning.search import tune

    search_space = _search_space(config, task_name, model)
    if not search_space:
        return _err(
            f"No tuning search space configured for {task_name}/{model}. "
            "Add one under config 'tuning' or ask the task owner."
        )

    frame, split = load_data_and_split(config)
    X_train, y_train, _, _ = get_train_validation_xy(frame, split, task_name)

    n_splits = int(config.get("tuning", {}).get("cv_folds", 5))
    seed = int(config.get("project", {}).get("seed", split.seed))

    print(f"Tuning {model} ({task_name}) on {len(X_train):,} train rows "
          f"with {n_splits}-fold CV...")
    best_pipeline, best_params, results = tune(
        pipeline,
        search_space,
        task_name,
        X_train,
        y_train,
        random_state=seed,
        n_splits=n_splits,
    )

    out_dir = _resolve(config.get("paths", {}).get("outputs", "outputs")) / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{artifact_name(task_name, model, tuned=True)}_cv.csv"
    results.to_csv(results_path, index=False)

    artifact_path, sidecar_path = save_trained_artifact(
        best_pipeline,
        task=task_name,
        model=model,
        artifacts_dir=_artifacts_dir(config),
        data_sha256=_data_sha256(config),
        split_seed=split.seed,
        tuned=True,
        extra={"best_params": {str(k): str(v) for k, v in best_params.items()}},
    )
    print(f"Best params:   {best_params}")
    print(f"CV results:    {results_path}")
    print(f"Saved model:   {artifact_path}")
    print(f"Saved sidecar: {sidecar_path}")
    return 0


def _search_space(config: dict[str, Any], task: str, model: str) -> dict[str, Any]:
    """Read a search space from config, if the team defined one.

    Expected shape (optional):
        tuning:
          search_spaces:
            classification:
              "Random Forest":
                classifier__n_estimators: [100, 200]
    """

    spaces = (
        config.get("tuning", {})
        .get("search_spaces", {})
        .get(task, {})
        .get(model, {})
    )
    return dict(spaces) if isinstance(spaces, dict) else {}


# --------------------------------------------------------------------------- #
# evaluate
# --------------------------------------------------------------------------- #
def run_evaluate(config: dict[str, Any], *, task: str, model: str) -> int:
    """Evaluate one or all saved models on the held-out test split.

    This is the only command that reads the test indices.
    """

    try:
        task_name = normalize_task(task)
    except ValueError as exc:
        return _err(str(exc))

    if model.strip().lower() != "all":
        try:
            model = resolve_model_name(task_name, model)
        except ModelNotRegisteredError as exc:
            return _err(str(exc))

    if task_name == "classification":
        output_root = _resolve(config.get("paths", {}).get("outputs", "outputs"))
        metrics_root = _resolve(
            config.get("paths", {}).get("metrics", "outputs/metrics")
        )
        final_path = output_root / "classification" / "m2_final_test_metrics.csv"
        if final_path.exists():
            saved = pd.read_csv(final_path)
            if model.strip().lower() != "all":
                saved = saved.loc[
                    saved["model"].astype(str).str.casefold()
                    == model.strip().casefold()
                ]
            if saved.empty:
                return _err(
                    f"No saved final classification results match {model!r}."
                )
            print("Reusing saved final classification metrics; test rows were not read.")
            print(saved.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
            return 0

        app_metrics = metrics_root / "classification_test_metrics.csv"
        if app_metrics.exists():
            saved = pd.read_csv(app_metrics)
            if model.strip().lower() != "all":
                stems = {
                    artifact_name(task_name, model),
                    artifact_name(task_name, model, tuned=True),
                }
                saved = saved.loc[saved["artifact"].isin(stems)]
            if saved.empty:
                return _err(
                    f"No saved classification metrics match {model!r}."
                )
            print("Reusing saved classification metrics; test rows were not read.")
            print(saved.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
            return 0

    from src.evaluation.metrics import classification_metrics, regression_metrics

    artifacts_dir = _artifacts_dir(config)
    models_dir = artifacts_dir / "models"

    wanted = _models_to_evaluate(task_name, model, models_dir)
    if not wanted:
        return _err(
            f"No saved {task_name} artifacts found in {models_dir}. "
            "Train one first: python main.py train "
            f"--task {task_name} --model <name>"
        )

    frame, split = load_data_and_split(config)
    X_test, y_test = get_test_xy(frame, split, task_name)

    bundle = load_artifacts(wanted, artifacts_dir=models_dir)
    rows: list[dict[str, Any]] = []
    for name in wanted:
        if name not in bundle.loaded_artifacts:
            print(f"warning: artifact {name!r} could not be loaded", file=sys.stderr)
            continue
        pipeline = bundle.get(name)
        y_pred = pipeline.predict(X_test)
        if task_name == "classification":
            y_true = pd.to_numeric(y_test, errors="coerce").astype("int64")
            metrics = classification_metrics(y_true, y_pred)
            metrics.pop("confusion_matrix", None)
        else:
            metrics = regression_metrics(y_test, y_pred)
        rows.append({"artifact": name, **metrics})

    if not rows:
        return _err("No artifacts could be evaluated.")

    table = pd.DataFrame(rows)
    out_dir = _resolve(config.get("paths", {}).get("metrics", "outputs/metrics"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{task_name}_test_metrics.csv"
    table.to_csv(out_path, index=False)

    print(f"Test evaluation ({task_name}), {len(X_test):,} held-out rows:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved: {out_path}")
    return 0


def _models_to_evaluate(task: str, model: str, models_dir: Path) -> list[str]:
    """Resolve the artifact stems to evaluate for a task."""

    if not models_dir.exists():
        return []
    present = sorted(p.stem for p in models_dir.glob(f"{task}_*.joblib"))
    if model.strip().lower() == "all":
        return present
    stems = {artifact_name(task, model), artifact_name(task, model, tuned=True)}
    return [s for s in present if s in stems]


# --------------------------------------------------------------------------- #
# predict (real-time inference)
# --------------------------------------------------------------------------- #
class PredictionError(Exception):
    """Raised when a prediction cannot be produced (no artifact, bad input)."""


def predict_records(
    config: dict[str, Any],
    *,
    task: str,
    records: list[dict[str, Any]],
    model: str | None = None,
) -> tuple[str, list[str]]:
    """Load a saved artifact and predict on in-memory records. Never fits.

    This is the shared core used by both the CLI ``predict`` command and the
    application shell's interactive prediction. It loads a saved pipeline,
    fills any missing contracted features, runs inference, and returns
    ``(target_name, rendered_labels)``. It never calls ``fit``.

    Raises
    ------
    PredictionError
        If no saved artifact exists for the task/model, or the task is unknown.
    """

    task_name = normalize_task(task)
    models_dir = _artifacts_dir(config) / "models"
    stem = _pick_predict_artifact(task_name, model, models_dir)
    if stem is None:
        raise PredictionError(
            f"No saved {task_name} artifact to predict with in {models_dir}. "
            f"Train one first: python main.py train --task {task_name} --model <name>"
        )

    bundle = load_artifacts([stem], artifacts_dir=models_dir, strict=True)
    pipeline = bundle.get(stem)
    sidecar = load_sidecar(models_dir / f"{stem}.joblib")

    filled = _fill_missing_features(records, sidecar)
    preds = predict_with_artifact(
        pipeline, filled, config=config, apply_feature_engineering=False
    )
    target = sidecar.get("target", task_name)
    labels = [_label(task_name, value) for value in preds.tolist()]
    return target, labels


def run_predict(
    config: dict[str, Any],
    *,
    task: str,
    model: str | None,
    input_path: str | None,
    values: dict[str, Any] | None = None,
) -> int:
    """Load a saved artifact and predict on new records. Never fits."""

    try:
        task_name = normalize_task(task)
    except ValueError as exc:
        return _err(str(exc))

    # Resolve records before loading the model so input errors are reported first.
    models_dir = _artifacts_dir(config) / "models"
    stem = _pick_predict_artifact(task_name, model, models_dir)
    sidecar = (
        load_sidecar(models_dir / f"{stem}.joblib") if stem is not None else {}
    )
    records = _read_records(input_path, values, sidecar)
    if records is None:
        return 1

    try:
        target, labels = predict_records(
            config, task=task_name, records=records, model=model
        )
    except PredictionError as exc:
        return _err(str(exc))

    for i, label in enumerate(labels):
        print(f"[{i}] {target} prediction: {label}")
    return 0


def _pick_predict_artifact(task: str, model: str | None, models_dir: Path) -> str | None:
    """Choose an explicitly requested or task-owner-selected artifact."""

    if not models_dir.exists():
        return None
    present = sorted(p.stem for p in models_dir.glob(f"{task}_*.joblib"))
    if not present:
        return None
    if model:
        tuned = artifact_name(task, model, tuned=True)
        base = artifact_name(task, model)
        for stem in (tuned, base):
            if stem in present:
                return stem
        return None
    for stem in present:
        try:
            if load_sidecar(models_dir / f"{stem}.joblib").get("selected"):
                return stem
        except FileNotFoundError:
            continue
    # If no task owner marked a selection, prefer a tuned artifact.
    tuned = [s for s in present if s.endswith("_tuned")]
    return (tuned or present)[0]


def _read_records(
    input_path: str | None,
    values: dict[str, Any] | None,
    sidecar: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Build input records from a JSON file or inline values."""

    if input_path:
        path = _resolve(input_path)
        if not path.exists():
            _err(f"Input file not found: {path}")
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else [payload]
    elif values:
        records = [values]
    else:
        _err(
            "No input provided. Use --input <file.json> or pass --set key=value pairs. "
            f"Required features: {sidecar.get('features', [])}"
        )
        return None
    return records


def _fill_missing_features(
    records: list[dict[str, Any]],
    sidecar: dict[str, Any],
) -> list[dict[str, Any]]:
    """Ensure every record carries all contracted features.

    Missing fields are filled with ``None`` so the saved pipeline's imputers
    handle them, and a one-line notice lists what was defaulted. This lets a
    partial form submission predict without raising a raw sklearn error.
    """

    features = list(sidecar.get("features", []))
    if not features:
        return records
    filled: list[dict[str, Any]] = []
    defaulted: set[str] = set()
    for record in records:
        complete = dict(record)
        for feature in features:
            if feature not in complete:
                complete[feature] = None
                defaulted.add(feature)
        filled.append(complete)
    if defaulted:
        print(
            f"note: {len(defaulted)} feature(s) not provided, defaulted to missing: "
            f"{', '.join(sorted(defaulted))}",
            file=sys.stderr,
        )
    return filled


def _label(task: str, value: Any) -> str:
    """Render a prediction value for display."""

    if task == "classification":
        code = int(round(float(value)))
        meaning = "canceled" if code == 1 else "not canceled"
        return f"{code} ({meaning})"
    return f"{float(value):.2f}"


# --------------------------------------------------------------------------- #
# cluster
# --------------------------------------------------------------------------- #
def run_cluster(config: dict[str, Any], *, algorithm: str) -> int:
    """Dispatch to Member 4's clustering pipeline."""

    valid = {"kmeans", "agglomerative", "gmm", "all"}
    algo = algorithm.strip().lower()
    if algo not in valid:
        return _err(
            f"Unknown clustering algorithm {algorithm!r}. "
            f"Choose one of: {', '.join(sorted(valid))}."
        )

    try:
        from src.clustering.clustering import run_clustering
    except Exception as exc:  # pragma: no cover - import-time failure surface
        return _err(
            f"Clustering module unavailable: {exc}. "
            "The clustering pipeline needs matplotlib and scipy; "
            "run: python -m pip install -r requirements.txt"
        )

    if "output_dir" not in config.get("paths", {}):
        return _err(
            "config paths.output_dir is not set; the clustering pipeline "
            "writes its run folders there. Add it to config.yaml, e.g. "
            "paths.output_dir: outputs/clustering."
        )

    try:
        cluster_config = _merge_clustering_config(config)
    except FileNotFoundError as exc:
        return _err(str(exc))

    print(
        f"Running the clustering comparison (KMeans, Agglomerative, GMM); "
        f"'{algo}' is the selection focus. This fits on the shared split's data."
    )
    result = run_clustering(cluster_config)
    print("\nClustering run completed.")
    print(f"Output directory: {result['output_dir']}")
    print(f"Models directory: {result['models_dir']}")
    print(f"Manifest:         {result['summary_path']}")
    print(f"Fixed K:          {result['fixed_k']}")
    return 0


def _merge_clustering_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the shared config merged with the clustering-scoped settings.

    Clustering's task settings live in ``src/clustering/clustering_config.yaml``
    (moved out of the shared ``config.yaml``). The pipeline needs one dict with
    both the shared contract (``project``/``data``/``split``/``paths``) and the
    clustering sections, so this overlays the clustering file on top of the
    shared config. Shared keys win on conflict.
    """

    import yaml

    cluster_path = project_root() / "src" / "clustering" / "clustering_config.yaml"
    if not cluster_path.exists():
        raise FileNotFoundError(
            f"Clustering config not found: {cluster_path}. "
            "It holds the clustering-specific sections moved out of config.yaml."
        )
    cluster_sections = yaml.safe_load(cluster_path.read_text(encoding="utf-8")) or {}
    merged = dict(cluster_sections)
    merged.update(config)  # shared config wins for any shared key
    return merged
