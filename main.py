
"""CSE382 City Hotel Booking Demand command-line entry point.

The CLI parses arguments and dispatches to the implementation modules under
``src/``. ``analyze`` is the milestone 1 command. Milestone 2 adds ``train``,
``tune``, ``evaluate``, ``predict``, ``cluster``, and the ``app`` shell. All
machine-learning logic stays in ``src/``; this file only parses and dispatches.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

import yaml

from src.analysis.summary import analyze_dataset, format_dataset_summary
from src.data.load import SchemaError


def build_parser() -> argparse.ArgumentParser:
    """Return the top-level command-line parser."""

    parser = argparse.ArgumentParser(
        prog="main.py",
        description="City Hotel booking-demand machine learning project.",
    )

    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the project configuration file (default: config.yaml).",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="command",
    )

    # ANALYZE COMMAND
    analyze = commands.add_parser(
        "analyze",
        help="Validate H2 and write the dataset summary.",
        description=(
            "Load the H2 dataset read-only, validate its schema, verify the "
            "cancellation/status consistency rule, and write the dataset "
            "summary used by the CLI and the application."
        ),
    )
    analyze.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    # TRAIN COMMAND
    train = commands.add_parser(
        "train",
        help="Fit a registered model on the train split and save the artifact.",
    )
    train.add_argument("--task", required=True, help="classification or regression.")
    train.add_argument("--model", required=True, help="Registered model name.")
    train.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    # TUNE COMMAND
    tune = commands.add_parser(
        "tune",
        help="Tune a model on train/validation only and save the best estimator.",
    )
    tune.add_argument("--task", required=True, help="classification or regression.")
    tune.add_argument(
        "--model",
        required=True,
        help="Registered model name; use 'all' for the full M2 classification search.",
    )
    tune.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    # EVALUATE COMMAND
    evaluate = commands.add_parser(
        "evaluate",
        help="Evaluate saved models on the held-out test split.",
    )
    evaluate.add_argument("--task", required=True, help="classification or regression.")
    evaluate.add_argument(
        "--model", default="all", help="Model name or 'all' (default: all)."
    )
    evaluate.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    # PREDICT COMMAND
    predict = commands.add_parser(
        "predict",
        help="Load a saved model and predict on new records (never fits).",
    )
    predict.add_argument("--task", required=True, help="classification or regression.")
    predict.add_argument("--model", default=None, help="Model name (optional).")
    predict.add_argument(
        "--input",
        dest="input_path",
        default=None,
        help="Path to a JSON file with one record or a list of records.",
    )
    predict.add_argument(
        "--set",
        dest="set_values",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Inline feature value; repeatable. Example: --set LeadTime=30.",
    )
    predict.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    # CLUSTER COMMAND
    cluster = commands.add_parser(
        "cluster",
        help="Run the clustering pipeline for an algorithm.",
    )
    cluster.add_argument(
        "--algorithm",
        required=True,
        help="kmeans, agglomerative, gmm, or all.",
    )
    cluster.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    # APP COMMAND
    app = commands.add_parser(
        "app",
        help="Launch the application shell over the saved outputs.",
    )
    app.add_argument(
        "--page",
        default=None,
        help=(
            "Show one page: dataset, train, comparison, tuning, adr, "
            "cancellation, clustering, or selected. Default: all pages."
        ),
    )
    app.add_argument(
        "--interactive",
        action="store_true",
        help="Enable interactive page navigation in the terminal.",
    )
    app.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    return parser


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate the YAML configuration mapping."""

    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    config = yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    )

    if not isinstance(config, dict):
        raise ValueError(
            f"Configuration must be a YAML mapping: {config_path}"
        )

    return config


def _parse_set_values(pairs: list[str] | None) -> dict[str, Any] | None:
    """Parse repeated --set KEY=VALUE options into a record dict."""

    if not pairs:
        return None

    record: dict[str, Any] = {}

    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")

        key, _, raw = item.partition("=")
        record[key.strip()] = _coerce(raw.strip())

    return record


def _coerce(value: str) -> Any:
    """Coerce a string to int/float when possible, else keep the string."""

    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue

    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)

        # ANALYZE
        if args.command == "analyze":
            summary, output_path = analyze_dataset(config)
            print(format_dataset_summary(summary, output_path))
            return 0

        from src.app import commands as cmd

        # TRAIN
        if args.command == "train":
            return cmd.run_train(config, task=args.task, model=args.model)

        # TUNE
        if args.command == "tune":
            return cmd.run_tune(config, task=args.task, model=args.model)

        # EVALUATE
        if args.command == "evaluate":
            return cmd.run_evaluate(config, task=args.task, model=args.model)

        # PREDICT
        if args.command == "predict":
            values = _parse_set_values(args.set_values)

            return cmd.run_predict(
                config,
                task=args.task,
                model=args.model,
                input_path=args.input_path,
                values=values,
            )

        # CLUSTER
        if args.command == "cluster":
            return cmd.run_cluster(config, algorithm=args.algorithm)

        # APP
        if args.command == "app":
            from src.app.shell import run_app

            return run_app(
                config,
                page=args.page,
                interactive=args.interactive,
            )

    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    except SchemaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
