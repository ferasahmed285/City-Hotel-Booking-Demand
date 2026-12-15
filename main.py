
"""CSE382 City Hotel Booking Demand command-line entry point.

The CLI parses arguments and dispatches to the implementation modules under
``src/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

import yaml

from src.analysis.summary import analyze_dataset, format_dataset_summary
from src.data.load import SchemaError
from src.clustering.clustering import run_clustering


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
    analyze.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Path to the project configuration file (overrides --config).",
    )

    # CLUSTER COMMAND
    cluster = commands.add_parser(
        "cluster",
        help="Run clustering analysis and save model artifacts.",
        description=(
            "Run K-Means, Agglomerative Clustering, and Gaussian "
            "Mixture Model analysis using the project configuration."
        ),
    )
    cluster.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Path to the project configuration file (overrides --config).",
    )

    # APP COMMAND
    app = commands.add_parser(
        "app",
        help="Launch the application over saved project outputs.",
        description=(
            "Display the application pages using existing saved outputs. "
            "This command does not rerun clustering or model training."
        ),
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
    app.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Path to the project configuration file (overrides --config).",
    )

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

        # CLUSTER
        if args.command == "cluster":
            result = run_clustering(config)

            print("\nClustering run completed.")
            print("Output directory:", result["output_dir"])
            print("Models directory:", result["models_dir"])
            print("Manifest:", result["summary_path"])
            print("Model bundle:", result["model_bundle_path"])
            print("Fixed K:", result["fixed_k"])

            return 0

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
