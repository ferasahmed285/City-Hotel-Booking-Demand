"""Application shell and navigation over the eight Section 13 surfaces.

The shell is a thin, dependency-free text UI. ``render_app`` returns the full
navigation plus one or all page bodies. The CLI ``app`` command prints the
result; an interactive loop is available when run with a TTY, including a live
prediction prompt for the ADR and cancellation tasks (Section 13: "enter/select
booking information and obtain a prediction"). Inference loads a saved artifact
and never retrains.
"""

from __future__ import annotations

from typing import Any

from src.app.dataio import project_root
from src.app.pages import PAGE_TITLES, PAGES, AppContext
from src.app.registry import feature_contract


# Tasks the interactive predictor can drive, keyed by the app page name.
_PREDICT_PAGES = {"adr": "regression", "cancellation": "classification"}


def _coerce(value: str) -> Any:
    """Coerce a typed string to int/float when possible, else keep the string."""

    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def _navigation() -> str:
    lines = ["City Hotel Booking Demand - Application", "", "Pages:"]
    lines.extend(f"  {key:<13} {title}" for key, title in PAGE_TITLES.items())
    lines.append("")
    lines.append("Type a page name, 'predict adr', 'predict cancellation', or 'quit'.")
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


def _prompt_prediction(config: dict[str, Any], task: str) -> None:
    """Prompt for booking fields and print a live prediction for one task.

    Reads the task's feature contract, asks for each field (blank = leave the
    value missing so the saved pipeline's imputer handles it), then loads the
    saved artifact and prints the prediction. Never retrains.
    """

    from src.app.commands import PredictionError, predict_records

    contract = feature_contract(task)
    features = list(contract["features"])  # type: ignore[arg-type]
    target = str(contract["target"])
    if not features:
        print(f"No feature contract registered for {task}; cannot predict.")
        return

    print(
        f"\nEnter booking information for the {target} prediction "
        f"({task}). Press Enter to leave a field blank (treated as missing)."
    )
    record: dict[str, Any] = {}
    for feature in features:
        try:
            raw = input(f"  {feature}: ").strip()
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
            f"note: only {provided} of {len(features)} fields provided; the rest "
            "are imputed, so the prediction may be unreliable. Fill more fields "
            "for a realistic result."
        )

    try:
        target_name, labels = predict_records(
            config, task=task, records=[record]
        )
    except PredictionError as exc:
        print(f"error: {exc}")
        return
    print(f"\n=> {target_name} prediction: {labels[0]}\n")


def run_app(config: dict[str, Any], *, page: str | None = None, interactive: bool = False) -> int:
    """Print the app. With interactive=True and a TTY, loop on page selection.

    In the interactive loop the user can also type ``predict adr`` or
    ``predict cancellation`` to enter booking information and obtain a live
    prediction from a saved artifact (never retrains).
    """

    if not interactive:
        print(render_app(config, page=page))
        return 0

    ctx = AppContext(config, project_root())
    print(_navigation())
    while True:
        try:
            choice = input("\nPage (or 'quit'): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice in {"quit", "q", "exit"}:
            return 0

        # "predict <task>" enters booking info and returns a live prediction.
        if choice.startswith("predict"):
            parts = choice.split()
            key = parts[1] if len(parts) > 1 else ""
            task = _PREDICT_PAGES.get(key)
            if task is None:
                print("Usage: predict adr | predict cancellation")
            else:
                _prompt_prediction(config, task)
            continue

        if choice in PAGES:
            print("\n" + PAGES[choice](ctx))
        else:
            print(f"Unknown page. Choose one of: {', '.join(PAGES)}")
