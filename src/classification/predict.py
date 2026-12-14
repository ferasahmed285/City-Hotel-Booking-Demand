"""Load the selected saved cancellation pipeline and predict one booking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.classification.features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "classification"


def predict_booking(
    record: dict[str, Any],
    *,
    artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, Any]:
    """Return the predicted label and model score without fitting anything."""

    artifact_path = Path(artifact_dir)
    metadata_path = artifact_path / "selected_model.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Selected classifier metadata not found: {metadata_path}. "
            "Run the classification tune command first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model_path = PROJECT_ROOT / metadata["artifact"]
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Saved classifier not found: {model_path}. Run the tune command first."
        )

    missing = [column for column in FEATURES if column not in record]
    if missing:
        raise ValueError(f"Input booking is missing required fields: {missing}")

    row = {column: record[column] for column in FEATURES}
    for column in NUMERIC_FEATURES:
        value = row[column]
        if value is not None:
            try:
                row[column] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{column} must be numeric or null") from exc
    for column in CATEGORICAL_FEATURES:
        if row[column] is not None:
            row[column] = str(row[column])

    model = joblib.load(model_path)
    features = pd.DataFrame([row], columns=FEATURES)
    label = int(model.predict(features)[0])
    result: dict[str, Any] = {
        "prediction": label,
        "label": "Canceled" if label == 1 else "Not canceled",
        "model": metadata["selected_model"],
    }
    if hasattr(model, "predict_proba"):
        result["cancellation_probability"] = float(model.predict_proba(features)[0, 1])
    elif hasattr(model, "decision_function"):
        result["decision_score"] = float(model.decision_function(features)[0])
        result["score_note"] = "Decision score; not a calibrated probability."
    return result


def _prompt_booking() -> dict[str, Any]:
    """Collect a booking from the terminal; blank fields become missing."""

    record: dict[str, Any] = {}
    print("Enter booking-time features. Press Enter for a missing value.")
    for column in FEATURES:
        raw = input(f"{column}: ").strip()
        if not raw:
            record[column] = None
        elif column in NUMERIC_FEATURES:
            try:
                record[column] = float(raw)
            except ValueError as exc:
                raise ValueError(f"{column} must be numeric or blank") from exc
        else:
            record[column] = raw
    return record


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Predict IsCanceled for a booking from a JSON record."
    )
    parser.add_argument(
        "--input",
        help="Path to a JSON booking; omit to enter its features interactively",
    )
    parser.add_argument(
        "--artifact-dir",
        default=str(DEFAULT_ARTIFACT_DIR),
        help="Directory containing the selected model metadata and pipeline",
    )
    args = parser.parse_args()

    if args.input:
        input_path = Path(args.input)
        record = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("Input JSON must contain one booking object")
    else:
        record = _prompt_booking()
    result = predict_booking(record, artifact_dir=args.artifact_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
