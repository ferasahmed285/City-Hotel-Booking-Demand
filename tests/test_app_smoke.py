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
