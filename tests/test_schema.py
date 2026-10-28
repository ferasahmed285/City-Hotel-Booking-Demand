from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.load import (
    SOURCE_COLUMNS,
    SchemaError,
    file_sha256,
    load_h2,
    validate_schema,
    write_schema_report,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "H2.csv"


@pytest.fixture(scope="module")
def h2() -> pd.DataFrame:
    return load_h2(DATA_PATH)


def test_exact_schema_and_shape(h2: pd.DataFrame) -> None:
    assert list(h2.columns) == list(SOURCE_COLUMNS)
    assert h2.shape == (79_330, 31)
    assert str(h2["IsCanceled"].dtype) == "Int64"
    assert str(h2["ADR"].dtype) == "float64"
    assert str(h2["ReservationStatusDate"].dtype).startswith("datetime64")


def test_known_sentinels_and_duplicates(h2: pd.DataFrame) -> None:
    assert int(h2["Country"].isna().sum()) == 24
    assert int(h2["Agent"].isna().sum()) == 8_131
    assert int(h2["Company"].isna().sum()) == 75_641
    assert int(h2["Children"].isna().sum()) == 4
    assert int(h2.duplicated().sum()) == 25_902


def test_known_invalid_values(h2: pd.DataFrame) -> None:
    report = validate_schema(h2, path=DATA_PATH)
    assert report.invalid_values["ADR <= 0"] == 1_208
    assert report.invalid_values["ADR > 1000 (outlier)"] == 1
    assert report.invalid_values["Adults == 0"] == 390
    assert report.invalid_values["zero guests"] == 167


def test_is_canceled_matches_reservation_status(h2: pd.DataFrame) -> None:
    expected = h2["ReservationStatus"].isin(["Canceled", "No-Show"]).astype("Int64")
    assert bool((h2["IsCanceled"] == expected).all())


def test_schema_rejects_missing_and_extra_columns(h2: pd.DataFrame) -> None:
    with pytest.raises(SchemaError):
        validate_schema(h2.drop(columns=["ADR"]))
    with pytest.raises(SchemaError):
        validate_schema(h2.assign(extra_column=1))


def test_schema_rejects_duplicate_columns(h2: pd.DataFrame) -> None:
    duplicated = pd.concat([h2, h2[["ADR"]]], axis=1)
    with pytest.raises(SchemaError, match="Duplicate columns"):
        validate_schema(duplicated)


def test_sentinel_normalization(tmp_path: Path) -> None:
    row = {column: "0" for column in SOURCE_COLUMNS}
    row.update(
        {
            "ArrivalDateMonth": "July",
            "Meal": " BB       ",
            "Country": " NULL ",
            "MarketSegment": "Online TA",
            "DistributionChannel": "TA/TO",
            "ReservedRoomType": "A               ",
            "AssignedRoomType": "A               ",
            "DepositType": "No Deposit     ",
            "Agent": "       NULL",
            "Company": "       NULL",
            "Children": " NA ",
            "CustomerType": "Transient",
            "ReservationStatus": "Check-Out",
            "ReservationStatusDate": "2015-07-01",
        }
    )
    sample_path = tmp_path / "sample.csv"
    pd.DataFrame([row], columns=SOURCE_COLUMNS).to_csv(sample_path, index=False)

    frame = load_h2(sample_path)

    assert pd.isna(frame.loc[0, "Country"])
    assert pd.isna(frame.loc[0, "Agent"])
    assert pd.isna(frame.loc[0, "Company"])
    assert pd.isna(frame.loc[0, "Children"])
    assert frame.loc[0, "Meal"] == "BB"
    assert frame.loc[0, "ReservedRoomType"] == "A"
    assert frame.loc[0, "DepositType"] == "No Deposit"
    assert frame.loc[0, "ReservationStatusDate"] == pd.Timestamp("2015-07-01")


def test_write_schema_report(h2: pd.DataFrame, tmp_path: Path) -> None:
    report = validate_schema(h2, path=DATA_PATH)
    output = tmp_path / "schema.json"
    write_schema_report(report, output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["rows"] == 79_330
    assert payload["columns"] == 31
    assert payload["duplicate_rows"] == 25_902
    assert payload["missing"]["Country"] == 24
    assert payload["numeric_ranges"]["ADR"] == {"min": 0.0, "max": 5400.0}


def test_file_sha256_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "value.txt"
    path.write_text("cse382", encoding="utf-8")
    assert file_sha256(path) == file_sha256(path)
    assert len(file_sha256(path)) == 64
