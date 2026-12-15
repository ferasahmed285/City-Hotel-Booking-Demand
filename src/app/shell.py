"""Application shell and navigation over the eight Section 13 surfaces.

The shell is a thin, dependency-free text UI. ``render_app`` returns the full
navigation plus one or all page bodies. The CLI ``app`` command prints the
result; an interactive loop is available when run with a TTY.
"""

from __future__ import annotations

from typing import Any

from src.app.dataio import project_root
from src.app.pages import PAGE_TITLES, PAGES, AppContext


def _navigation() -> str:
    lines = ["City Hotel Booking Demand - Application", "", "Pages:"]
    lines.extend(f"  {key:<13} {title}" for key, title in PAGE_TITLES.items())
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


def run_app(config: dict[str, Any], *, page: str | None = None, interactive: bool = False) -> int:
    """Print the app. With interactive=True and a TTY, loop on page selection."""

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
        if choice in PAGES:
            print("\n" + PAGES[choice](ctx))
        else:
            print(f"Unknown page. Choose one of: {', '.join(PAGES)}")
