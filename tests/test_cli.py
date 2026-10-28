from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from main import main
from src.data.load import file_sha256

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "H2.csv"


def write_config(tmp_path: Path, *, split_metadata: Path | None = None) -> Path:
    config = {
        "data": {"path": str(DATA_PATH)},
        "split": {
            "metadata_path": str(
                split_metadata or tmp_path / "missing_split_metadata.json"
            )
        },
        "paths": {"outputs": str(tmp_path / "outputs")},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_help_lists_analyze(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])

    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert "analyze" in captured.out
    assert "--config" in captured.out


def test_analyze_writes_dataset_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)

    assert main(["analyze", "--config", str(config_path)]) == 0

    summary_path = tmp_path / "outputs" / "analysis" / "dataset_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))

    assert payload["summary_version"] == 1
    assert payload["rows"] == 79_330
    assert payload["columns"] == 31
    assert payload["duplicate_rows"] == 25_902
    assert payload["missing"]["Country"] == 24

    analysis = payload["analysis"]
    assert analysis["targets"]["regression"]["name"] == "ADR"
    assert analysis["targets"]["regression"]["max"] == 5_400.0
    assert analysis["targets"]["classification"]["counts"] == {
        "0": 46_228,
        "1": 33_102,
    }
    assert analysis["consistency"]["verified"] is True
    assert analysis["consistency"]["mismatches"] == 0
    assert analysis["categoricals"]["ReservationStatus"]["top"][0] == {
        "value": "Check-Out",
        "count": 46_228,
    }
    assert analysis["split"]["available"] is False

    captured = capsys.readouterr()
    assert "Rows: 79,330" in captured.out
    assert "IsCanceled: 0=46,228, 1=33,102" in captured.out
    assert "ReservationStatus consistency: verified" in captured.out
    assert "Split: not created yet" in captured.out
    assert str(summary_path) in captured.out


def test_analyze_reads_shared_split_metadata(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    metadata_path = tmp_path / "split_seed42.json"
    metadata_path.write_text(
        json.dumps(
            {
                "seed": 42,
                "strategy": "random",
                "n_rows": 79_330,
                "train_size": 55_531,
                "validation_size": 11_899,
                "test_size": 11_900,
                "data_sha256": file_sha256(DATA_PATH),
                "commit": "abc1234",
            }
        ),
        encoding="utf-8",
    )
    config_path = write_config(tmp_path, split_metadata=metadata_path)

    assert main(["analyze", "--config", str(config_path)]) == 0

    payload = json.loads(
        (tmp_path / "outputs" / "analysis" / "dataset_summary.json").read_text(
            encoding="utf-8"
        )
    )
    split = payload["analysis"]["split"]
    assert split["available"] is True
    assert split["data_sha256_matches"] is True
    assert split["commit"] == "abc1234"
    assert split["train_size"] == 55_531

    captured = capsys.readouterr()
    assert "train=55,531, validation=11,899, test=11,900" in captured.out
    assert "data SHA-256 matches" in captured.out


def test_unknown_command_exits_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["frobnicate"])

    assert excinfo.value.code != 0
    assert "invalid choice" in capsys.readouterr().err


def test_missing_config_returns_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "missing.yaml"

    assert main(["analyze", "--config", str(missing)]) == 1
    assert "Configuration file not found" in capsys.readouterr().err
