"""Application shell and navigation over the eight Section 13 surfaces.

The shell is a thin, dependency-free text UI. ``render_app`` returns the full
navigation plus one or all page bodies. The CLI ``app`` command prints the
result; an interactive loop is available when run with a TTY.

The interactive loop is a one-stop console: besides viewing the eight result
pages, it can run the whole pipeline (``prepare``, ``train``, ``tune``,
``evaluate``, ``cluster``) and make a live prediction for the ADR and
cancellation tasks (Section 13: "enter/select booking information and obtain a
prediction"). Live prediction can type fields by hand or load a bundled sample
booking. Inference loads a saved artifact and never retrains.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.app.dataio import project_root
from src.app.pages import PAGE_TITLES, PAGES, AppContext
from src.app.registry import available_models, feature_contract


# Tasks the interactive predictor can drive, keyed by the app page name.
_PREDICT_PAGES = {"adr": "regression", "cancellation": "classification"}

# Bundled sample booking per task, so a live prediction needs no typing.
_SAMPLE_INPUTS = {
    "regression": "examples/adr_example.json",
    "classification": "examples/booking_example.json",
}

# Actions the interactive console can run, with a short description.
_ACTIONS = {
    "prepare": "Build the shared train/validation/test split (run this first).",
    "train": "Fit a model on the training split and save it.",
    "tune": "Tune a model on train/validation and save the best.",
    "evaluate": "Score saved models on the held-out test split.",
    "cluster": "Run a clustering algorithm (kmeans, agglomerative, gmm, all).",
}

# Actions that take a while; we confirm before starting them.
_SLOW_ACTIONS = {"train", "tune", "evaluate", "cluster", "prepare"}


def _coerce(value: str) -> Any:
    """Coerce a typed string to int/float when possible, else keep the string."""

    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def _navigation() -> str:
    """The friendly top menu: numbered pages, actions, and prediction."""

    lines = ["=" * 60, "  City Hotel Booking Demand - Application", "=" * 60, ""]
    lines.append("View results (type the name or its number):")
    for index, (key, title) in enumerate(PAGE_TITLES.items(), start=1):
        lines.append(f"  {index}. {key:<13} {title}")
    lines.append("")
    lines.append("Make a live prediction:")
    lines.append("  predict adr            price (ADR) for a booking")
    lines.append("  predict cancellation   will a booking be canceled?")
    lines.append("  (add 'sample' to use a bundled example, e.g. 'predict adr sample')")
    lines.append("")
    lines.append("Run the pipeline:")
    for name, desc in _ACTIONS.items():
        lines.append(f"  {name:<22} {desc}")
    lines.append("")
    lines.append("  help                   show this menu again")
    lines.append("  quit                   leave the application")
    return "\n".join(lines)


def render_app(config: dict[str, Any], *, page: str | None = None) -> str:
    """Render the navigation and one page, or all pages when page is None."""

    ctx = AppContext(config, project_root())
    header = _navigation()

    if page is None:
        bodies = []
        for key in PAGES:
            bodies.append("=" * 60)
            bodies.append(f"[{key}] {PAGE_TITLES[key]}")
            bodies.append("-" * 60)
            bodies.append(PAGES[key](ctx))
        return "\n".join([header, "", *bodies])

    if page not in PAGES:
        valid = ", ".join(PAGES)
        return f"{header}\n\nUnknown page {page!r}. Choose one of: {valid}."

    body = PAGES[page](ctx)
    return "\n".join([header, "", "=" * 60, f"[{page}] {PAGE_TITLES[page]}", "-" * 60, body])


# A number -> page-name map so users can type "1" instead of "dataset".
_PAGE_BY_NUMBER = {str(i): key for i, key in enumerate(PAGE_TITLES, start=1)}


def _load_sample_records(task: str) -> list[dict[str, Any]] | None:
    """Load the bundled sample booking(s) for a task, or None if unavailable."""

    rel = _SAMPLE_INPUTS.get(task)
    if not rel:
        return None
    path = project_root() / rel
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list) and data:
        return [r for r in data if isinstance(r, dict)]
    return None


def _run_prediction(config: dict[str, Any], task: str, records: list[dict[str, Any]]) -> None:
    """Load the saved artifact and print a prediction for each record."""

    from src.app.commands import PredictionError, predict_records

    try:
        target_name, labels = predict_records(config, task=task, records=records)
    except PredictionError as exc:
        print(f"\nSorry, I could not make that prediction: {exc}")
        print("Tip: train or tune the model first (type 'train' or 'tune').\n")
        return
    if len(labels) == 1:
        print(f"\n  => {target_name} prediction: {labels[0]}\n")
    else:
        print(f"\n  => {target_name} predictions:")
        for i, label in enumerate(labels, start=1):
            print(f"       booking {i}: {label}")
        print()


def _prompt_prediction(config: dict[str, Any], task: str) -> None:
    """Prompt for booking fields and print a live prediction for one task.

    Reads the task's feature contract, asks for each field (blank = leave the
    value missing so the saved pipeline's imputer handles it), then loads the
    saved artifact and prints the prediction. Never retrains.
    """

    contract = feature_contract(task)
    features = list(contract["features"])  # type: ignore[arg-type]
    target = str(contract["target"])
    if not features:
        print(f"No feature contract registered for {task}; cannot predict.")
        return

    print(
        f"\nEnter booking information for the {target} prediction ({task})."
        f"\nThere are {len(features)} fields. Press Enter to skip a field "
        "(it will be filled in automatically)."
    )
    record: dict[str, Any] = {}
    for position, feature in enumerate(features, start=1):
        try:
            raw = input(f"  [{position}/{len(features)}] {feature}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n(cancelled)")
            return
        if raw:
            record[feature] = _coerce(raw)

    provided = len(record)
    if provided == 0:
        print("No fields entered; nothing to predict.")
        return
    if provided < max(3, len(features) // 2):
        print(
            f"\nnote: you filled {provided} of {len(features)} fields; the rest "
            "are guessed, so the result may be unreliable. Fill more fields "
            "for a realistic prediction."
        )

    _run_prediction(config, task, [record])


def _predict_from_sample(config: dict[str, Any], task: str) -> None:
    """Load the bundled sample booking and predict, with no typing needed."""

    records = _load_sample_records(task)
    if not records:
        rel = _SAMPLE_INPUTS.get(task, "(none)")
        print(f"\nNo sample input found at {rel}; type the fields instead.\n")
        return
    count = len(records)
    noun = "booking" if count == 1 else "bookings"
    print(f"\nUsing the bundled sample ({count} {noun} from "
          f"{_SAMPLE_INPUTS[task]}).")
    _run_prediction(config, task, records)


def _handle_predict(config: dict[str, Any], parts: list[str]) -> None:
    """Dispatch 'predict <task> [sample]' from the interactive loop."""

    key = parts[1] if len(parts) > 1 else ""
    task = _PREDICT_PAGES.get(key)
    if task is None:
        print("Usage: predict adr | predict cancellation   (add 'sample' to "
              "use a bundled example)")
        return
    use_sample = len(parts) > 2 and parts[2] in {"sample", "example"}
    if use_sample:
        _predict_from_sample(config, task)
    else:
        _prompt_prediction(config, task)


def _confirm(prompt: str) -> bool:
    """Ask a yes/no question; default no. Returns True only on an explicit yes."""

    try:
        answer = input(f"{prompt} [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"y", "yes"}


def _ask_task() -> str | None:
    """Ask which task (classification or regression), accepting short forms."""

    try:
        raw = input("  Task (classification / regression): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if raw in {"c", "class", "classification"}:
        return "classification"
    if raw in {"r", "reg", "regression"}:
        return "regression"
    print(f"  Unknown task {raw!r}. Expected classification or regression.")
    return None


def _ask_model(task: str, *, allow_all: bool) -> str | None:
    """Show the registered models for a task and ask the user to pick one."""

    models = available_models(task)
    options = ", ".join(models)
    extra = " (or 'all')" if allow_all else ""
    print(f"  Available {task} models: {options}{extra}")
    try:
        raw = input("  Model: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if not raw:
        print("  No model entered.")
        return None
    return raw


def _handle_action(config: dict[str, Any], action: str) -> None:
    """Run a pipeline action from the interactive loop, with friendly prompts."""

    from src.app import commands as cmd

    if action in _SLOW_ACTIONS and action != "prepare":
        pass  # per-action confirmation happens after we know task/model.

    if action == "prepare":
        print("\nThis builds the shared split from data/H2.csv. It is quick but "
              "overwrites the existing split file.")
        if not _confirm("Build the split now?"):
            print("(skipped)\n")
            return
        from src.data.prepare import main as prepare_main

        code = prepare_main([])
        print("Done.\n" if code == 0 else "That did not finish cleanly.\n")
        return

    if action == "cluster":
        try:
            algorithm = input(
                "  Algorithm (kmeans / agglomerative / gmm / all): "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if algorithm not in {"kmeans", "agglomerative", "gmm", "all"}:
            print(f"  Unknown algorithm {algorithm!r}.")
            return
        if not _confirm(f"Run clustering '{algorithm}'? This can take a while"):
            print("(skipped)\n")
            return
        print()
        cmd.run_cluster(config, algorithm=algorithm)
        print()
        return

    # train / tune / evaluate all need a task and a model.
    task = _ask_task()
    if task is None:
        return
    allow_all = action in {"tune", "evaluate"}
    model = _ask_model(task, allow_all=allow_all)
    if model is None:
        return

    if not _confirm(f"Run {action} for {task}/{model}? This can take a while"):
        print("(skipped)\n")
        return

    print()
    if action == "train":
        cmd.run_train(config, task=task, model=model)
    elif action == "tune":
        cmd.run_tune(config, task=task, model=model)
    elif action == "evaluate":
        cmd.run_evaluate(config, task=task, model=model)
    print()


def run_app(config: dict[str, Any], *, page: str | None = None, interactive: bool = False) -> int:
    """Print the app. With interactive=True and a TTY, loop on user input.

    The interactive loop accepts a page name or its number, ``predict adr`` /
    ``predict cancellation`` (optionally with ``sample``), the pipeline actions
    (``prepare``, ``train``, ``tune``, ``evaluate``, ``cluster``), ``help`` and
    ``quit``. Predictions and pages never retrain; actions do the work their
    name says and ask for confirmation first.
    """

    if not interactive:
        print(render_app(config, page=page))
        return 0

    ctx = AppContext(config, project_root())
    print(_navigation())
    while True:
        try:
            choice = input("\nWhat would you like to do? ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not choice:
            continue
        if choice in {"quit", "q", "exit"}:
            print("Goodbye.")
            return 0
        if choice in {"help", "h", "?", "menu"}:
            print("\n" + _navigation())
            continue

        # "predict <task> [sample]" -> live prediction.
        if choice.startswith("predict"):
            _handle_predict(config, choice.split())
            continue

        # Pipeline actions (train/tune/evaluate/cluster/prepare).
        if choice in _ACTIONS:
            _handle_action(config, choice)
            continue

        # A number selects a page by its menu position.
        if choice in _PAGE_BY_NUMBER:
            choice = _PAGE_BY_NUMBER[choice]

        if choice in PAGES:
            print("\n" + PAGES[choice](ctx))
        else:
            print(
                f"I didn't understand {choice!r}. Type 'help' to see the menu, "
                "a page name or number, 'predict adr', or 'quit'."
            )
