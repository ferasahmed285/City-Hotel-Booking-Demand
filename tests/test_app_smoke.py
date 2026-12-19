"""App shell smoke tests: modules import, pages render, no retraining."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.app.pages import PAGES, PAGE_TITLES
from src.app.shell import render_app

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path) -> dict:
    return {
        "project": {"seed": 42},
        "data": {"path": str(ROOT / "data" / "H2.csv")},
        "split": {"path": str(ROOT / "artifacts" / "splits" / "split_seed42.npz")},
        "paths": {
            "artifacts": str(tmp_path / "artifacts"),
            "outputs": str(tmp_path / "outputs"),
            "metrics": str(tmp_path / "outputs" / "metrics"),
            "output_dir": str(tmp_path / "outputs" / "clustering"),
        },
    }


def test_all_eight_pages_declared() -> None:
    assert set(PAGES) == set(PAGE_TITLES)
    assert len(PAGES) == 8


def test_render_all_pages_with_no_outputs(tmp_path: Path) -> None:
    """With no saved outputs, every page renders a helpful empty-state."""

    text = render_app(_config(tmp_path), page=None)
    for title in PAGE_TITLES.values():
        assert title in text
    # Empty-state guidance points the user at the command to produce data.
    assert "python main.py analyze" in text
    assert "python main.py cluster" in text


def test_single_page_render(tmp_path: Path) -> None:
    text = render_app(_config(tmp_path), page="dataset")
    assert "Dataset Information" in text


def test_unknown_page_reports_options(tmp_path: Path) -> None:
    text = render_app(_config(tmp_path), page="nonexistent")
    assert "Unknown page" in text


SPLIT_PATH = ROOT / "artifacts" / "splits" / "split_seed42.npz"


@pytest.mark.skipif(not SPLIT_PATH.exists(), reason="shared split not built")
def test_interactive_predict_returns_live_prediction(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The interactive shell's 'predict' path returns a live prediction.

    Section 13: the app must let the user enter booking information and obtain a
    prediction. This drives that path end to end without retraining.
    """

    from src.app.artifacts import save_trained_artifact
    from src.app.dataio import get_train_validation_xy, load_data_and_split
    from src.app.registry import feature_contract
    from src.app.shell import run_app
    from src.classification.classification import get_classification_models

    config = _config(tmp_path)
    frame, split = load_data_and_split(config)
    X_train, y_train, _, _ = get_train_validation_xy(frame, split, "classification")
    knn = get_classification_models()["KNN"]
    knn.fit(X_train.iloc[:400], y_train.iloc[:400].astype("int64"))
    save_trained_artifact(
        knn,
        task="classification",
        model="KNN",
        artifacts_dir=tmp_path / "artifacts",
        data_sha256="x",
        split_seed=42,
    )

    # Feed: choose the cancellation predictor, answer the first two fields, leave
    # the rest blank (imputed), then quit.
    features = list(feature_contract("classification")["features"])
    scripted = ["predict cancellation", "100", "2"] + [""] * (len(features) - 2) + ["quit"]
    responses = iter(scripted)
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(responses))

    code = run_app(config, interactive=True)
    out = capsys.readouterr().out
    assert code == 0
    assert "IsCanceled prediction" in out


def test_interactive_predict_rejects_unknown_task(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """'predict <bad>' prints usage instead of attempting a prediction."""

    from src.app.shell import run_app

    responses = iter(["predict wizardry", "quit"])
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(responses))
    code = run_app(_config(tmp_path), interactive=True)
    out = capsys.readouterr().out
    assert code == 0
    assert "Usage: predict adr | predict cancellation" in out


def test_help_and_number_navigation(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """'help' reprints the menu and a number selects the matching page."""

    from src.app.shell import run_app

    # "1" is the first page (dataset); "help" reprints the menu; then quit.
    responses = iter(["1", "help", "quit"])
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(responses))
    code = run_app(_config(tmp_path), interactive=True)
    out = capsys.readouterr().out
    assert code == 0
    # Page 1 is the dataset page.
    assert "Dataset Information" in out
    # The menu lists the actions, proving 'help' reprinted it.
    assert "Run the pipeline:" in out


def test_unknown_input_gives_friendly_hint(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unrecognized command points the user at 'help' rather than erroring."""

    from src.app.shell import run_app

    responses = iter(["flibbertigibbet", "quit"])
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(responses))
    code = run_app(_config(tmp_path), interactive=True)
    out = capsys.readouterr().out
    assert code == 0
    assert "Type 'help'" in out


def test_action_declined_does_not_run(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Answering 'no' to the confirmation skips the action (no training)."""

    from src.app.shell import run_app

    # Choose train -> classification -> Random Forest -> decline -> quit.
    responses = iter(["train", "classification", "Random Forest", "n", "quit"])
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(responses))
    code = run_app(_config(tmp_path), interactive=True)
    out = capsys.readouterr().out
    assert code == 0
    assert "(skipped)" in out
    # It never reached the training handler (which would print "Training ...").
    assert "Training" not in out


@pytest.mark.skipif(not SPLIT_PATH.exists(), reason="shared split not built")
def test_predict_from_bundled_sample(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'predict cancellation sample' predicts from the bundled example file."""

    from src.app.artifacts import save_trained_artifact
    from src.app.dataio import get_train_validation_xy, load_data_and_split
    from src.app.shell import run_app
    from src.classification.classification import get_classification_models

    config = _config(tmp_path)
    frame, split = load_data_and_split(config)
    X_train, y_train, _, _ = get_train_validation_xy(frame, split, "classification")
    knn = get_classification_models()["KNN"]
    knn.fit(X_train.iloc[:400], y_train.iloc[:400].astype("int64"))
    save_trained_artifact(
        knn,
        task="classification",
        model="KNN",
        artifacts_dir=tmp_path / "artifacts",
        data_sha256="x",
        split_seed=42,
    )

    # No field typing: just ask for the sample, then quit.
    responses = iter(["predict cancellation sample", "quit"])
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(responses))
    code = run_app(config, interactive=True)
    out = capsys.readouterr().out
    assert code == 0
    assert "bundled sample" in out
    assert "IsCanceled prediction" in out

