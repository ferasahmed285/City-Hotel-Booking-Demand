"""Artifact naming and sidecar metadata for saved pipelines.

A trained pipeline is saved with :func:`src.inference.loader.save_artifact`
under a deterministic name, accompanied by a JSON sidecar that records how it
was produced: task, model, feature contract, split seed, and the data SHA-256.
Inference reads the sidecar to build prediction forms and to check that the
artifact matches the current dataset.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from src.app.registry import feature_contract
from src.inference.loader import save_artifact


def artifact_name(task: str, model: str, *, tuned: bool = False) -> str:
    """Return the filesystem-safe artifact stem for a task/model pair."""

    slug = model.strip().lower().replace(" ", "_")
    suffix = "_tuned" if tuned else ""
    return f"{task}_{slug}{suffix}"


def save_trained_artifact(
    pipeline: Any,
    *,
    task: str,
    model: str,
    artifacts_dir: str | Path,
    data_sha256: str,
    split_seed: int,
    tuned: bool = False,
    extra: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save a fitted pipeline and its JSON sidecar.

    Returns (artifact_path, sidecar_path).
    """

    name = artifact_name(task, model, tuned=tuned)
    models_dir = Path(artifacts_dir) / "models"
    artifact_path = save_artifact(pipeline, name, artifacts_dir=models_dir)

    contract = feature_contract(task)
    sidecar = {
        "name": name,
        "task": task,
        "model": model,
        "tuned": tuned,
        "features": list(contract["features"]),  # type: ignore[arg-type]
        "numeric_features": list(contract["numeric"]),  # type: ignore[arg-type]
        "categorical_features": list(contract["categorical"]),  # type: ignore[arg-type]
        "target": contract["target"],
        "split_seed": split_seed,
        "data_sha256": data_sha256,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_entry": type(pipeline).__name__,
    }
    if extra:
        sidecar.update(extra)

    sidecar_path = artifact_path.with_suffix(".json")
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return artifact_path, sidecar_path


def load_sidecar(artifact_path: str | Path) -> dict[str, Any]:
    """Read the JSON sidecar next to a ``.joblib`` artifact."""

    sidecar_path = Path(artifact_path).with_suffix(".json")
    if not sidecar_path.exists():
        raise FileNotFoundError(f"Artifact sidecar not found: {sidecar_path}")
    return json.loads(sidecar_path.read_text(encoding="utf-8"))
