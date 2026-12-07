
import csv
import json
from pathlib import Path
from datetime import datetime, timezone


# Columns that every experiment will have
FIELDNAMES = [
    "task",
    "model",
    "stage",
    "metrics",
    "time_seconds",
    "timestamp"
]


def log_experiment(
    task,
    model,
    stage,
    metrics,
    time_seconds,
    filepath="results/experiments.csv"
):
    """
    Append one experiment's results to a CSV file.

    Parameters
    ----------
    task : str
        classification, regression, or clustering.

    model : str
        Model name, e.g. Random Forest.

    stage : str
        baseline or tuned.

    metrics : dict
        Dictionary containing evaluation metrics.

    time_seconds : float
        Time spent fitting or tuning the model.

    filepath : str
        Where the CSV results will be stored.
    """

    # Validate the stage
    if stage not in ["baseline", "tuned"]:
        raise ValueError("stage must be 'baseline' or 'tuned'.")

    # Validate the metrics
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary.")

    # Validate execution time
    if time_seconds < 0:
        raise ValueError("time_seconds cannot be negative.")

    # Convert filepath into a Path object
    filepath = Path(filepath)

    # Create the parent folder if it doesn't exist
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Check whether the file already exists and has content
    file_exists = filepath.exists() and filepath.stat().st_size > 0

    # Open in append mode so old experiments are preserved
    with filepath.open("a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        # Write column names only for a new/empty file
        if not file_exists:
            writer.writeheader()

        # Add the new experiment
        writer.writerow({
            "task": task,
            "model": model,
            "stage": stage,
            "metrics": json.dumps(metrics),
            "time_seconds": round(float(time_seconds), 4),
            "timestamp": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
        })

    return filepath
