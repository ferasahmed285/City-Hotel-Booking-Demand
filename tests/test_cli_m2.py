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


def test_resolve_model_name_is_case_and_separator_insensitive() -> None:
    """``--model random_forest`` resolves to the registered ``Random Forest``."""

    from src.app.registry import resolve_model_name

    for spelling in ("Random Forest", "random forest", "random_forest",
                     "random-forest", "RANDOM FOREST", "  Random   Forest "):
        assert resolve_model_name("regression", spelling) == "Random Forest"
    # Classification registered name resolves the same way.
    assert resolve_model_name("classification", "knn") == "KNN"


def test_resolve_model_name_unknown_raises() -> None:
    from src.app.registry import ModelNotRegisteredError, resolve_model_name

    with pytest.raises(ModelNotRegisteredError):
        resolve_model_name("regression", "not_a_model")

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


def test_shared_config_has_no_clustering_sections() -> None:
    """The shared config holds only the cross-task contract, not clustering."""

    shared = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    clustering_only = {
        "random", "cleaning", "feature_engineering", "features",
        "preprocessing", "outliers", "analysis", "plots", "kmeans",
        "stability", "gmm", "dendrogram", "feature_decisions",
    }
    assert clustering_only.isdisjoint(shared.keys())
    # The cross-task contract stays in the shared file.
    for key in ("project", "data", "split", "paths"):
        assert key in shared


def test_merge_clustering_config_restores_all_sections() -> None:
    """Merging the clustering-scoped file yields every section the pipeline needs."""

    from src.app.commands import _merge_clustering_config

    shared = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    merged = _merge_clustering_config(shared)
    required = [
        "project", "data", "split", "paths", "random", "cleaning",
        "feature_engineering", "features", "preprocessing", "outliers",
        "analysis", "plots", "kmeans", "stability", "feature_decisions",
        "gmm", "dendrogram",
    ]
    assert [s for s in required if s not in merged] == []
    # Shared keys win: output_dir comes from the shared contract.
    assert merged["paths"]["output_dir"] == shared["paths"]["output_dir"]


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
