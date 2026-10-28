from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from src.data.prepare import main

BASE_CONFIG = {
    "data": {"path": "data/H2.csv"},
    "split": {
        "strategy": "random",
        "train_fraction": 0.70,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
        "seed": 42,
        "path": "artifacts/splits/split_seed42.npz",
        "metadata_path": "artifacts/splits/split_seed42.json",
        "stratify": None,
    },
    "paths": {"outputs": "outputs"},
}


@pytest.mark.parametrize(
    ("strategy", "stratify", "message"),
    [
        ("bogus", None, "split.strategy"),
        ("random", "IsCanceled", "split.stratify is set"),
        ("stratified", None, "split.stratify is null"),
    ],
)
def test_rejects_inconsistent_split_config(
    tmp_path: Path,
    strategy: str,
    stratify: str | None,
    message: str,
) -> None:
    config = copy.deepcopy(BASE_CONFIG)
    config["split"]["strategy"] = strategy
    config["split"]["stratify"] = stratify
    config["paths"]["outputs"] = str(tmp_path / "outputs")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        main(["--config", str(config_path)])
