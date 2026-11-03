"""Build the dataset summary used by ``main.py analyze`` and the app.

The top level of the summary is the schema/data-quality report produced by
:mod:`src.data.load`. The ``analysis`` section adds target profiles, category
frequencies, the cancellation/status consistency check, and the shared-split
metadata. Everything is computed once here so the application can read saved
results instead of rerunning EDA on startup.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.data.load import (
    CATEGORICAL_COLUMNS,
    SchemaReport,
    file_sha256,
    load_h2,
    validate_schema,
)

SUMMARY_VERSION = 1
TOP_CATEGORIES = 10
CONSISTENCY_RULE = (
    "IsCanceled = 1 exactly when ReservationStatus is Canceled or No-Show"
)


def analyze_dataset(config: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
    """Load and validate H2, then write the shared dataset summary.

    Returns the summary payload and the path it was written to.
    """

    data_path = Path(config["data"]["path"])
    frame = load_h2(data_path)
    report = validate_schema(frame, path=data_path)
    data_sha256 = file_sha256(data_path)

    split_config = config.get("split", {})
    summary = build_dataset_summary(
        frame,
        report,
        data_sha256=data_sha256,
        split_metadata_path=split_config.get("metadata_path"),
    )

    output_path = (
        Path(config.get("paths", {}).get("outputs", "outputs"))
        / "analysis"
        / "dataset_summary.json"
    )
    write_dataset_summary(summary, output_path)
    return summary, output_path


def build_dataset_summary(
    frame: pd.DataFrame,
    report: SchemaReport,
    *,
    data_sha256: str,
    split_metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable dataset summary.

    The schema report stays at the top level for backward compatibility. New
    consumers should read the ``analysis`` section.
    """

    summary = report.to_dict()
    summary["summary_version"] = SUMMARY_VERSION
    summary["analysis"] = {
        "data_sha256": data_sha256,
        "targets": {
            "regression": _numeric_profile(frame, "ADR"),
            "classification": _classification_profile(frame, "IsCanceled"),
        },
        "consistency": _cancellation_consistency(frame),
        "arrival_years": _value_counts(frame, "ArrivalDateYear"),
        "categoricals": {
            column: _categorical_profile(frame, column)
            for column in CATEGORICAL_COLUMNS
            if column in frame.columns
        },
        "split": _split_profile(split_metadata_path, data_sha256),
    }
    return summary


def write_dataset_summary(summary: Mapping[str, Any], path: str | Path) -> None:
    """Write a dataset summary to JSON, creating parent directories."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def format_dataset_summary(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> str:
    """Format the saved summary as a concise human-readable report."""

    analysis = summary["analysis"]
    regression = analysis["targets"]["regression"]
    classification = analysis["targets"]["classification"]
    consistency = analysis["consistency"]
    split = analysis["split"]

    missing_total = sum(int(value) for value in summary["missing"].values())
    lines = [
        f"Dataset: {summary['path']}",
        f"Rows: {int(summary['rows']):,}",
        f"Columns: {int(summary['columns'])}",
        f"Missing values: {missing_total:,}",
        f"Duplicate rows: {int(summary['duplicate_rows']):,}",
    ]

    if regression["non_null"]:
        lines.append(
            "ADR: "
            f"min={_format_number(regression['min'])}, "
            f"max={_format_number(regression['max'])}, "
            f"mean={_format_number(regression['mean'])}, "
            f"missing={int(regression['missing']):,}"
        )
    else:
        lines.append("ADR: no non-null values")

    counts = classification["counts"]
    lines.append(
        "IsCanceled: "
        f"0={int(counts.get('0', 0)):,}, "
        f"1={int(counts.get('1', 0)):,} "
        f"(positive rate={_format_rate(classification['positive_rate'])})"
    )

    if consistency["verified"]:
        lines.append(f"ReservationStatus consistency: verified ({CONSISTENCY_RULE})")
    else:
        lines.append(
            "ReservationStatus consistency: "
            f"FAILED ({int(consistency['mismatches']):,} mismatches; "
            f"{CONSISTENCY_RULE})"
        )

    if split["available"]:
        match = (
            "data SHA-256 matches"
            if split.get("data_sha256_matches")
            else "data SHA-256 MISMATCH"
        )
        lines.append(
            "Split: "
            f"train={int(split['train_size']):,}, "
            f"validation={int(split['validation_size']):,}, "
            f"test={int(split['test_size']):,} "
            f"(seed={split['seed']}, strategy={split['strategy']}; {match})"
        )
    else:
        lines.append(
            "Split: not created yet "
            "(run `python -m src.data.prepare` before modelling)"
        )

    lines.extend(f"Warning: {warning}" for warning in summary.get("warnings", []))
    lines.append(f"Summary: {output_path}")
    return "\n".join(lines)


def _numeric_profile(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    if column not in frame.columns:
        return {
            "name": column,
            "non_null": 0,
            "missing": int(len(frame)),
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
        }

    values = pd.to_numeric(frame[column], errors="coerce")
    valid = values.dropna()
    return {
        "name": column,
        "non_null": int(valid.size),
        "missing": int(values.isna().sum()),
        "min": _optional_float(valid.min()),
        "max": _optional_float(valid.max()),
        "mean": _optional_float(valid.mean()),
        "median": _optional_float(valid.median()),
        "std": _optional_float(valid.std()),
    }


def _classification_profile(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    if column not in frame.columns:
        return {
            "name": column,
            "counts": {},
            "rates": {},
            "positive_rate": None,
            "missing": int(len(frame)),
        }

    series = frame[column]
    counts = series.value_counts(dropna=True).sort_index()
    total = int(counts.sum())
    count_map = {_label(value): int(count) for value, count in counts.items()}
    rate_map = {
        label: (count / total if total else None)
        for label, count in count_map.items()
    }
    positive = count_map.get("1", 0)
    return {
        "name": column,
        "counts": count_map,
        "rates": rate_map,
        "positive_rate": (positive / total if total else None),
        "missing": int(series.isna().sum()),
    }


def _cancellation_consistency(frame: pd.DataFrame) -> dict[str, Any]:
    required = {"IsCanceled", "ReservationStatus"}
    if not required.issubset(frame.columns):
        return {
            "rule": CONSISTENCY_RULE,
            "verified": False,
            "mismatches": None,
        }

    expected = frame["ReservationStatus"].isin(["Canceled", "No-Show"])
    actual = frame["IsCanceled"].fillna(-1).astype("int64")
    mismatches = int((actual != expected.astype("int64")).sum())
    return {
        "rule": CONSISTENCY_RULE,
        "verified": mismatches == 0,
        "mismatches": mismatches,
    }


def _value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if column not in frame.columns:
        return {}
    counts = frame[column].dropna().value_counts().sort_index()
    return {_label(value): int(count) for value, count in counts.items()}


def _categorical_profile(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    series = frame[column]
    counts = series.dropna().value_counts().head(TOP_CATEGORIES)
    return {
        "cardinality": int(series.nunique(dropna=True)),
        "missing": int(series.isna().sum()),
        "top": [
            {"value": str(value), "count": int(count)}
            for value, count in counts.items()
        ],
    }


def _split_profile(
    path: str | Path | None,
    data_sha256: str,
) -> dict[str, Any]:
    section: dict[str, Any] = {
        "available": False,
        "metadata_path": str(path) if path is not None else None,
    }
    if path is None:
        return section

    metadata_path = Path(path)
    if not metadata_path.exists():
        return section

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        section["error"] = str(exc)
        return section

    for key in (
        "seed",
        "strategy",
        "n_rows",
        "train_size",
        "validation_size",
        "test_size",
        "data_sha256",
        "commit",
        "created_at",
    ):
        if key in metadata:
            section[key] = metadata[key]
    section["available"] = True
    section["data_sha256_matches"] = metadata.get("data_sha256") == data_sha256
    return section


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _label(value: Any) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (int, float)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _format_number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.2f}"


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"
