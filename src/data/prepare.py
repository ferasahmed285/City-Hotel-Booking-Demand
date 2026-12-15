"""Bootstrap the H2 dataset for the project.

This command validates the raw dataset, writes a schema/data-quality report,
creates the single shared train/validation/test split, and saves it with
metadata. It is safe to rerun: the split is deterministic for a given seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from ..analysis.summary import build_dataset_summary, write_dataset_summary
from .load import file_sha256, load_h2, validate_schema
from .split import make_split, save_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate H2 and create the shared train/validation/test split."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the project configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--commit",
        default=None,
        help=(
            "Optional commit SHA to record in split metadata. "
            "Omit it when the working tree is not committed."
        ),
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    data_path = Path(config["data"]["path"])
    split_config = config["split"]
    paths = config["paths"]

    strategy = str(split_config.get("strategy", "random")).strip().lower()
    if strategy not in {"random", "stratified", "grouped"}:
        raise ValueError(
            "split.strategy must be 'random', 'stratified', or 'grouped', "
            f"got {strategy!r}"
        )

    stratify_column = split_config.get("stratify")
    if strategy == "stratified" and not stratify_column:
        raise ValueError(
            "split.strategy is 'stratified' but split.stratify is null; "
            "set split.stratify to the target column"
        )
    if strategy == "random" and stratify_column:
        raise ValueError(
            "split.stratify is set but split.strategy is 'random'; "
            "set split.strategy to 'stratified' or clear split.stratify"
        )
    if strategy == "grouped" and stratify_column:
        raise ValueError(
            "split.stratify is set but split.strategy is 'grouped'; "
            "grouped and stratified cannot be combined"
        )

    frame = load_h2(data_path)
    report = validate_schema(frame, path=data_path)
    data_sha256 = file_sha256(data_path)

    report_path = Path(paths["outputs"]) / "analysis" / "dataset_summary.json"

    stratify = frame[stratify_column] if strategy == "stratified" else None
    # Group-aware split keys on a full-row hash so every copy of a duplicate
    # booking lands in the same part, removing exact-duplicate leakage.
    groups = (
        pd.util.hash_pandas_object(frame, index=False).to_numpy()
        if strategy == "grouped"
        else None
    )

    split = make_split(
        len(frame),
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
        test_fraction=float(split_config["test_fraction"]),
        seed=int(split_config["seed"]),
        stratify=stratify,
        groups=groups,
    )
    metadata_path = save_split(
        split,
        split_config["path"],
        data_sha256=data_sha256,
        commit=args.commit,
        metadata_path=split_config.get("metadata_path"),
    )
    summary = build_dataset_summary(
        frame,
        report,
        data_sha256=data_sha256,
        split_metadata_path=metadata_path,
    )
    write_dataset_summary(summary, report_path)

    print(f"Loaded {len(frame):,} rows x {len(frame.columns)} columns from {data_path}")
    print(f"Duplicate rows: {report.duplicate_rows:,}")
    print(f"Missing values: {sum(report.missing.values()):,}")
    print(f"Schema and analysis summary: {report_path}")
    print(
        "Split: "
        f"train={split.train_size:,}, "
        f"validation={split.validation_size:,}, "
        f"test={split.test_size:,} "
        f"(seed={split.seed}, strategy={split.strategy})"
    )
    print(f"Split metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
