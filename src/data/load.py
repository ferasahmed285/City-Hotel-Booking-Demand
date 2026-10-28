"""Read and validate the City Hotel (H2) booking dataset.

The loader is intentionally read-only. It normalizes documented sentinels and
whitespace, validates the exact source schema, and reports data-quality facts.
It does not impute, encode, scale, drop duplicates, or filter rows; those
decisions belong to the preprocessing pipeline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

# Exact source labels from Section 4 of the project description.
SOURCE_COLUMNS: tuple[str, ...] = (
    "IsCanceled",
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "AssignedRoomType",
    "BookingChanges",
    "DepositType",
    "Agent",
    "Company",
    "DaysInWaitingList",
    "CustomerType",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "ReservationStatus",
    "ReservationStatusDate",
)

BINARY_COLUMNS: tuple[str, ...] = ("IsCanceled", "IsRepeatedGuest")

INTEGER_COLUMNS: tuple[str, ...] = (
    "IsCanceled",
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
)

FLOAT_COLUMNS: tuple[str, ...] = ("ADR",)

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "AssignedRoomType",
    "DepositType",
    "Agent",
    "Company",
    "CustomerType",
    "ReservationStatus",
)

DATE_COLUMNS: tuple[str, ...] = ("ReservationStatusDate",)

# Literal sentinel strings present in the published CSV. They are mapped to
# missing values after whitespace normalization. "NA" appears in Children;
# "NULL" appears in Country, Agent, and Company.
SENTINELS: frozenset[str] = frozenset({"", "NULL", "NA"})


class SchemaError(ValueError):
    """Raised when the dataset does not match the required H2 schema."""

    def __init__(self, report: "SchemaReport") -> None:
        self.report = report
        super().__init__("Schema validation failed: " + "; ".join(report.errors))


@dataclass
class SchemaReport:
    """Data-quality report produced by :func:`validate_schema`."""

    path: str
    rows: int
    columns: int
    column_names: list[str]
    dtypes: dict[str, str]
    missing: dict[str, int]
    duplicate_rows: int
    cardinality: dict[str, int]
    numeric_ranges: dict[str, dict[str, float | None]]
    invalid_values: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def ok(self) -> bool:
        """Return True when no hard schema errors were found."""

        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


def load_h2(
    path: str | Path = "data/H2.csv",
    *,
    validate: bool = True,
) -> pd.DataFrame:
    """Load H2.csv, normalize documented sentinels, and validate its schema.

    Parameters
    ----------
    path:
        Path to the raw H2 CSV file.
    validate:
        When True (default), run :func:`validate_schema` and raise
        :class:`SchemaError` on missing, extra, or duplicate columns.

    Returns
    -------
    pandas.DataFrame
        The normalized dataset in the original row and column order.
    """

    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"H2 dataset not found: {data_path}")

    raw = pd.read_csv(
        data_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
    )
    frame = _normalize(raw)

    if validate:
        validate_schema(frame, path=data_path)

    return frame


def validate_schema(
    df: pd.DataFrame,
    *,
    path: str | Path | None = None,
    strict: bool = True,
) -> SchemaReport:
    """Validate the 31-label H2 schema and collect quality information.

    The function checks column names, duplicate columns, row count, missing
    values, duplicate rows, category cardinality, numeric ranges, and a set of
    known invalid/unusual values. It does not modify the DataFrame.

    Raises
    ------
    SchemaError
        If hard schema errors exist and ``strict`` is True.
    """

    actual_columns = list(df.columns)
    duplicate_columns = [
        str(column)
        for column, is_duplicate in zip(actual_columns, df.columns.duplicated())
        if is_duplicate
    ]
    missing_columns = [column for column in SOURCE_COLUMNS if column not in actual_columns]
    extra_columns = [column for column in actual_columns if column not in SOURCE_COLUMNS]

    errors: list[str] = []
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")
    if extra_columns:
        errors.append(f"Unexpected columns: {extra_columns}")
    if duplicate_columns:
        errors.append(f"Duplicate columns: {duplicate_columns}")
    if df.empty:
        errors.append("Dataset contains zero rows")

    # Column access by label is ambiguous when labels repeat. Build the
    # data-quality section from the first occurrence of each label so that a
    # duplicate-column schema still produces a report and a clear SchemaError.
    report_frame = (
        df if not duplicate_columns else df.loc[:, ~df.columns.duplicated()]
    )

    report = SchemaReport(
        path=str(path) if path is not None else "<memory>",
        rows=int(len(df)),
        columns=int(len(actual_columns)),
        column_names=actual_columns,
        dtypes={column: str(dtype) for column, dtype in report_frame.dtypes.items()},
        missing={
            column: int(report_frame[column].isna().sum())
            for column in report_frame.columns
        },
        duplicate_rows=int(report_frame.duplicated().sum()),
        cardinality={
            column: int(report_frame[column].nunique(dropna=True))
            for column in report_frame.columns
        },
        numeric_ranges=_numeric_ranges(report_frame),
        invalid_values=_invalid_value_counts(report_frame),
        errors=errors,
    )

    if report.duplicate_rows:
        report.warnings.append(
            f"{report.duplicate_rows:,} exact duplicate rows; do not drop them "
            "without a justified cleaning decision"
        )
    missing_total = sum(report.missing.values())
    if missing_total:
        report.warnings.append(
            f"{missing_total:,} missing values after sentinel normalization"
        )
    for label, count in report.invalid_values.items():
        if count:
            report.warnings.append(f"{count:,} rows flagged: {label}")

    if strict and report.errors:
        raise SchemaError(report)

    return report


def write_schema_report(report: SchemaReport, path: str | Path) -> None:
    """Write a schema report to JSON, creating parent directories as needed."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize whitespace and sentinels, then apply documented dtypes."""

    frame = raw.copy()

    for column in frame.columns:
        frame[column] = frame[column].astype("string").str.strip()
        frame[column] = frame[column].mask(frame[column].isin(SENTINELS), pd.NA)

    for column in INTEGER_COLUMNS:
        converted = pd.to_numeric(frame[column], errors="coerce")
        non_null = converted.dropna()
        if len(non_null) and not bool((non_null % 1 == 0).all()):
            frame[column] = converted.astype("float64")
        else:
            frame[column] = converted.astype("Int64")

    for column in FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")

    for column in DATE_COLUMNS:
        frame[column] = pd.to_datetime(
            frame[column],
            errors="coerce",
            format="%Y-%m-%d",
        )

    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].astype("string")

    return frame


def _numeric_ranges(df: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Return min/max for the numeric source columns that are present."""

    ranges: dict[str, dict[str, float | None]] = {}
    for column in (*INTEGER_COLUMNS, *FLOAT_COLUMNS):
        if column not in df.columns:
            continue
        series = pd.to_numeric(df[column], errors="coerce")
        minimum = series.min()
        maximum = series.max()
        ranges[column] = {
            "min": None if pd.isna(minimum) else float(minimum),
            "max": None if pd.isna(maximum) else float(maximum),
        }
    return ranges


def _invalid_value_counts(df: pd.DataFrame) -> dict[str, int]:
    """Count known invalid or unusual values without changing the data."""

    checks: dict[str, pd.Series] = {}

    if "ADR" in df.columns:
        adr = pd.to_numeric(df["ADR"], errors="coerce")
        checks["ADR <= 0"] = adr <= 0
        checks["ADR > 1000 (outlier)"] = adr > 1000

    if "Adults" in df.columns:
        checks["Adults == 0"] = df["Adults"] == 0

    guest_columns = ["Adults", "Children", "Babies"]
    if all(column in df.columns for column in guest_columns):
        guests = sum(
            pd.to_numeric(df[column], errors="coerce").fillna(0)
            for column in guest_columns
        )
        checks["zero guests"] = guests == 0

    for column in (
        "LeadTime",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Children",
        "Babies",
    ):
        if column in df.columns:
            checks[f"{column} < 0"] = pd.to_numeric(df[column], errors="coerce") < 0

    if "IsCanceled" in df.columns:
        checks["IsCanceled not in {0, 1}"] = df["IsCanceled"].notna() & ~df[
            "IsCanceled"
        ].isin([0, 1])

    if "IsRepeatedGuest" in df.columns:
        checks["IsRepeatedGuest not in {0, 1}"] = df[
            "IsRepeatedGuest"
        ].notna() & ~df["IsRepeatedGuest"].isin([0, 1])

    if "ReservationStatusDate" in df.columns:
        checks["ReservationStatusDate parse failure"] = df[
            "ReservationStatusDate"
        ].isna()

    return {label: int(mask.sum()) for label, mask in checks.items()}
