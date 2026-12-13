"""Milestone 2 CLI command dispatch, error paths, and exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from main import main
from src.app.artifacts import save_trained_artifact
from src.classification.classification import get_classification_models

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "H2.csv"
SPLIT_PATH = ROOT / "artifacts" / "splits" / "split_seed42.npz"


def _config(tmp_path: Path) -> Path:
    config = {
        "project": {"seed": 42},
        "data": {"path": str(DATA_PATH), "classification_target": "IsCanceled"},
        "split": {"path": str(SPLIT_PATH)},
        "paths": {
            "artifacts": str(tmp_path / "artifacts"),
            "outputs": str(tmp_path / "outputs"),
            "metrics": str(tmp_path / "outputs" / "metrics"),
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_help_lists_m2_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in ("train", "tune", "evaluate", "predict", "cluster", "app"):
        assert command in out


def test_train_unknown_model_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["train", "--task", "classification", "--model", "Nope",
                 "--config", str(_config(tmp_path))])
    assert code == 1
    assert "No classification model named 'Nope'" in capsys.readouterr().err


def test_unknown_regression_model_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["train", "--task", "regression", "--model", "Nope",
                 "--config", str(_config(tmp_path))])
    assert code == 1
    assert "No regression model named 'Nope'" in capsys.readouterr().err

def test_unknown_task_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["train", "--task", "wizardry", "--model", "KNN",
                 "--config", str(_config(tmp_path))])
    assert code == 1
    assert "Unknown task" in capsys.readouterr().err


def test_evaluate_without_artifacts_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["evaluate", "--task", "classification", "--model", "all",
                 "--config", str(_config(tmp_path))])
    assert code == 1
    assert "No saved classification artifacts" in capsys.readouterr().err


def test_cluster_unknown_algorithm_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["cluster", "--algorithm", "telepathy",
                 "--config", str(_config(tmp_path))])
    assert code == 1
    assert "Unknown clustering algorithm" in capsys.readouterr().err


@pytest.mark.skipif(not SPLIT_PATH.exists(), reason="shared split not built")
def test_predict_round_trip_with_saved_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Save a KNN artifact, then predict from a partial record (no retrain)."""

    config_path = _config(tmp_path)
    knn = get_classification_models()["KNN"]

    # Fit on a tiny slice so the test stays fast; the command path under test
    # is predict (load + infer), not training speed.
    from src.app.dataio import get_train_validation_xy, load_data_and_split

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frame, split = load_data_and_split(config)
    X_train, y_train, _, _ = get_train_validation_xy(frame, split, "classification")
    knn.fit(X_train.iloc[:500], y_train.iloc[:500].astype("int64"))

    save_trained_artifact(
        knn,
        task="classification",
        model="KNN",
        artifacts_dir=tmp_path / "artifacts",
        data_sha256="x",
        split_seed=42,
    )

    booking = tmp_path / "booking.json"
    booking.write_text(json.dumps({"LeadTime": 100, "Adults": 2}), encoding="utf-8")

    code = main(["predict", "--task", "classification", "--model", "KNN",
                 "--input", str(booking), "--config", str(config_path)])
    assert code == 0
    assert "IsCanceled prediction" in capsys.readouterr().out
