
import csv
import json
import pytest

from src.evaluation.logger import log_experiment


def test_logger_creates_file_and_appends_rows(tmp_path):

    # Use a temporary CSV so the test doesn't create fake
    # experiment results in our actual project folder.
    filepath = tmp_path / "results" / "experiments.csv"

    first_metrics = {
        "accuracy": 0.85,
        "f1": 0.80
    }

    second_metrics = {
        "MAE": 12.5,
        "RMSE": 18.2
    }

    # Log the first experiment
    log_experiment(
        task="classification",
        model="Logistic Regression",
        stage="baseline",
        metrics=first_metrics,
        time_seconds=2.4,
        filepath=filepath
    )

    # Log a second experiment
    log_experiment(
        task="regression",
        model="Linear Regression",
        stage="tuned",
        metrics=second_metrics,
        time_seconds=5.1,
        filepath=filepath
    )

    # Read the CSV
    with filepath.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    # Check that both experiments were saved
    assert len(rows) == 2

    # Check the first experiment
    assert rows[0]["task"] == "classification"
    assert rows[0]["model"] == "Logistic Regression"
    assert rows[0]["stage"] == "baseline"
    assert json.loads(rows[0]["metrics"]) == first_metrics
    assert float(rows[0]["time_seconds"]) == 2.4

    # Check the second experiment
    assert rows[1]["task"] == "regression"
    assert rows[1]["stage"] == "tuned"
    assert json.loads(rows[1]["metrics"]) == second_metrics


def test_logger_rejects_invalid_stage(tmp_path):

    with pytest.raises(ValueError):
        log_experiment(
            task="classification",
            model="Random Forest",
            stage="unknown",
            metrics={"accuracy": 0.9},
            time_seconds=2.0,
            filepath=tmp_path / "experiments.csv"
        )
