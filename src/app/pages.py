"""Dependency-free render functions for the application surfaces.

Each page returns plain text built from saved outputs and artifacts. Nothing
here retrains or recomputes EDA: pages read ``outputs/analysis/*``,
``outputs/metrics/*``, ``outputs/tuning/*``, the clustering ``summary.json``
manifest, and the saved model sidecars under ``artifacts/models/``.

Keeping the app dependency-free means a clean clone with only the pinned
requirements can launch it. The CLI is the primary graded interface; this
shell renders the eight Section 13 surfaces for the demo.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.app.registry import TASKS, available_models, feature_contract


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _read_csv_rows(path: Path, limit: int = 20) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:limit]


def _fmt(value: Any) -> str:
    """Render a cell: round float-looking values to 4 decimals, pass others through."""

    text = str(value)
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    # Keep integers and empty cells readable; round only real decimals.
    if text.strip() == "" or number.is_integer():
        return text
    return f"{number:.4f}"


def _table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "(no rows)"
    headers = list(rows[0].keys())
    cells = [{h: _fmt(r.get(h, "")) for h in headers} for r in rows]
    widths = {h: max(len(h), *(len(cells_row[h]) for cells_row in cells)) for h in headers}
    line = "  ".join(h.ljust(widths[h]) for h in headers)
    sep = "  ".join("-" * widths[h] for h in headers)
    body = [
        "  ".join(cells_row[h].ljust(widths[h]) for h in headers) for cells_row in cells
    ]
    return "\n".join([line, sep, *body])


class AppContext:
    """Resolves the saved-output locations the pages read."""

    def __init__(self, config: dict[str, Any], root: Path) -> None:
        self.config = config
        self.root = root
        paths = config.get("paths", {})
        self.outputs = self._resolve(paths.get("outputs", "outputs"))
        self.metrics = self._resolve(paths.get("metrics", "outputs/metrics"))
        self.artifacts = self._resolve(paths.get("artifacts", "artifacts"))
        self.clustering_out = self._resolve(
            paths.get("output_dir", "outputs/clustering")
        )

    def _resolve(self, value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else self.root / candidate


# --------------------------------------------------------------------------- #
# The eight Section 13 surfaces
# --------------------------------------------------------------------------- #
def page_dataset_information(ctx: AppContext) -> str:
    """Surface 1: dataset facts from the saved analysis summary (no EDA)."""

    summary = _read_json(ctx.outputs / "analysis" / "dataset_summary.json")
    if summary is None:
        return (
            "Dataset Information\n"
            "No analysis summary found. Run: python main.py analyze"
        )
    analysis = summary.get("analysis", {})
    targets = analysis.get("targets", {})
    consistency = analysis.get("consistency", {})
    split = analysis.get("split", {})
    lines = [
        "Dataset Information",
        f"Rows: {summary.get('rows'):,}  Columns: {summary.get('columns')}",
        f"Exact duplicate rows: {summary.get('duplicate_rows'):,}",
        f"Regression target (ADR) max: {targets.get('regression', {}).get('max')}",
        f"IsCanceled counts: {targets.get('classification', {}).get('counts')}",
        f"Status consistency verified: {consistency.get('verified')} "
        f"(mismatches={consistency.get('mismatches')})",
    ]
    if split.get("available"):
        lines.append(
            f"Split: train={split.get('train_size'):,}, "
            f"validation={split.get('validation_size'):,}, "
            f"test={split.get('test_size'):,}"
        )
    else:
        lines.append("Split: not created yet (run python -m src.data.prepare)")
    return "\n".join(lines)


def page_train_or_load(ctx: AppContext) -> str:
    """Surface 2: which models are registered and which are saved on disk."""

    models_dir = ctx.artifacts / "models"
    saved = sorted(p.stem for p in models_dir.glob("*.joblib")) if models_dir.exists() else []
    lines = ["Train or Load Models", "", "Registered models per task:"]
    for task in TASKS:
        models = available_models(task) or ["(none registered yet)"]
        lines.append(f"  {task}: {', '.join(models)}")
    lines.append("")
    lines.append("Saved artifacts (loadable without retraining):")
    lines.extend(f"  {name}" for name in saved) if saved else lines.append("  (none)")
    lines.append("")
    lines.append("Train with: python main.py train --task <task> --model <model>")
    return "\n".join(lines)


def page_model_comparison(ctx: AppContext) -> str:
    """Surface 3: comparison from saved metrics (never retrains)."""

    lines = ["Model Comparison (from saved test metrics)"]
    found = False
    for task in TASKS:
        rows = _read_csv_rows(ctx.metrics / f"{task}_test_metrics.csv")
        if rows:
            found = True
            lines.append(f"\n{task}:")
            lines.append(_table(rows))
    if not found:
        lines.append(
            "\nNo saved metrics. Run: python main.py evaluate --task <task> --model all"
        )
    return "\n".join(lines)


def page_tuning_results(ctx: AppContext) -> str:
    """Surface 4: cross-validation results saved by the tune command."""

    tuning_dir = ctx.outputs / "tuning"
    files = sorted(tuning_dir.glob("*_cv.csv")) if tuning_dir.exists() else []
    if not files:
        return (
            "Tuning Results\n"
            "No tuning runs saved. Run: python main.py tune --task <task> --model <model>"
        )
    lines = ["Tuning Results (cross-validation)"]
    for path in files:
        lines.append(f"\n{path.stem}:")
        lines.append(_table(_read_csv_rows(path, limit=5)))
    return "\n".join(lines)


def page_adr_prediction(ctx: AppContext) -> str:
    """Surface 5: ADR (regression) prediction form contract."""

    return _prediction_page("regression", ctx)


def page_cancellation_prediction(ctx: AppContext) -> str:
    """Surface 6: cancellation (classification) prediction form contract."""

    return _prediction_page("classification", ctx)


def _prediction_page(task: str, ctx: AppContext) -> str:
    contract = feature_contract(task)
    models_dir = ctx.artifacts / "models"
    saved = (
        sorted(p.stem for p in models_dir.glob(f"{task}_*.joblib"))
        if models_dir.exists()
        else []
    )
    title = "ADR Prediction" if task == "regression" else "Cancellation Prediction"
    features = list(contract["features"])  # type: ignore[arg-type]
    lines = [
        f"{title} ({task})",
        f"Target: {contract['target']}",
    ]
    if not features:
        lines.append("No feature contract registered yet (no task owner).")
    else:
        lines.append(f"Form fields ({len(features)}): {', '.join(features)}")
    if saved:
        lines.append(f"Saved models: {', '.join(saved)}")
        lines.append(
            "Predict in-app: run 'python main.py app --interactive', then type "
            f"'predict {'adr' if task == 'regression' else 'cancellation'}'."
        )
        lines.append(
            f"Predict via CLI: python main.py predict --task {task} --input booking.json"
        )
    else:
        lines.append("No saved model yet; train one before predicting.")
    return "\n".join(lines)


def page_clustering_analysis(ctx: AppContext) -> str:
    """Surface 7: clustering results via Member 4's summary.json manifest."""

    manifest = _read_json(ctx.clustering_out / "summary.json")
    if manifest is None:
        return (
            "Clustering Analysis\n"
            "No clustering manifest found. Run: python main.py cluster --algorithm all"
        )
    lines = ["Clustering Analysis (from summary.json manifest)"]

    for key in ("generated_at", "selected_algorithm", "selected_k", "n_rows_used"):
        if key in manifest:
            lines.append(f"  {key}: {manifest[key]}")

    agg = manifest.get("selected_agglomerative")
    if isinstance(agg, dict):
        lines.append(
            f"  agglomerative: k={agg.get('k')}, linkage={agg.get('linkage')}"
        )

    compared = manifest.get("algorithms_compared")
    if isinstance(compared, list):
        lines.append(f"  algorithms compared: {', '.join(map(str, compared))}")

    if "selection_reason" in manifest:
        lines.append(f"  selection reason: {manifest['selection_reason']}")

    for section in ("figures", "profiles", "models"):
        block = manifest.get(section)
        if isinstance(block, dict) and block:
            lines.append(f"  {section}:")
            lines.extend(f"    {k}: {v}" for k, v in block.items())
    return "\n".join(lines)


def page_selected_model(ctx: AppContext) -> str:
    """Surface 8: the selected model and its saved evaluation information."""

    lines = ["Selected Model and Evaluation"]
    found = False
    for task in TASKS:
        rows = _read_csv_rows(ctx.metrics / f"{task}_test_metrics.csv")
        if not rows:
            continue
        found = True
        key = "f1" if task == "classification" else "RMSE"
        reverse = task == "classification"
        try:
            best = sorted(
                rows, key=lambda r: float(r.get(key, 0)), reverse=reverse
            )[0]
            lines.append(
                f"\n{task}: selected {best.get('artifact')} "
                f"({key}={_fmt(best.get(key))})"
            )
        except (ValueError, IndexError):
            lines.append(f"\n{task}: metrics present but {key!r} missing")
    if not found:
        lines.append("\nNo evaluated models yet. Run evaluate first.")
    return "\n".join(lines)


PAGES: dict[str, Any] = {
    "dataset": page_dataset_information,
    "train": page_train_or_load,
    "comparison": page_model_comparison,
    "tuning": page_tuning_results,
    "adr": page_adr_prediction,
    "cancellation": page_cancellation_prediction,
    "clustering": page_clustering_analysis,
    "selected": page_selected_model,
}

PAGE_TITLES: dict[str, str] = {
    "dataset": "Dataset information",
    "train": "Train or load models",
    "comparison": "Model comparison",
    "tuning": "Tuning results",
    "adr": "ADR prediction",
    "cancellation": "Cancellation prediction",
    "clustering": "Clustering analysis",
    "selected": "Selected model and evaluation",
}
