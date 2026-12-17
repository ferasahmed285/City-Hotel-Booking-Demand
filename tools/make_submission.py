"""Build the submission ZIP and run a clean-extraction smoke test.

The submission archive must contain the complete source-code repository but
must NOT contain trained model files or serialized fitted pipelines
(AGENT.md: "Do not include trained model files or serialized fitted pipelines
in the ZIP"). Rather than re-implement that exclusion by hand, this script
packs the tracked tree at a commit via ``git archive`` -- so anything the
repository's ``.gitignore`` keeps out (``*.joblib``, ``*.pkl``, ``*.npz``,
caches, ``.venv``) is already absent. It then double-checks that no excluded
file slipped in, stamps the commit SHA into a manifest, and extracts the ZIP
into a throwaway directory to confirm it unpacks and the test suite runs.

Usage
-----
    python tools/make_submission.py                 # build + smoke test
    python tools/make_submission.py --no-smoke-test # build only
    python tools/make_submission.py --allow-dirty   # skip clean-tree check
    python tools/make_submission.py --output dist/  # choose output directory

The script is deliberately dependency-free (standard library only) so it runs
on a clean clone with just the pinned requirements, or none at all.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

# Files that must never appear in the submission archive. These mirror the
# model/pipeline rules in .gitignore; the check is a safety net in case a file
# was ever force-added past .gitignore.
EXCLUDED_SUFFIXES = (".joblib", ".pkl", ".pickle", ".npy", ".npz")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str, cwd: Path = PROJECT_ROOT) -> str:
    """Run a git command and return its stripped stdout, raising on failure."""

    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed:\n{result.stderr.strip()}"
        )
    return result.stdout.strip()


def _ensure_git_repo() -> None:
    try:
        _git("rev-parse", "--is-inside-work-tree")
    except (RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(
            f"error: this script must run inside the git repository. {exc}"
        )


def _working_tree_is_clean() -> bool:
    return _git("status", "--porcelain") == ""


def _commit_sha(short: bool = False) -> str:
    return _git("rev-parse", "--short", "HEAD") if short else _git("rev-parse", "HEAD")


def _repo_url() -> str:
    try:
        return _git("remote", "get-url", "origin")
    except RuntimeError:
        return "(no origin remote configured)"


def _tracked_files() -> list[str]:
    """Return the repository-relative paths git would include in an archive."""

    listing = _git("ls-files")
    return [line for line in listing.splitlines() if line]


def _check_no_excluded(paths: list[str]) -> list[str]:
    """Return tracked paths whose suffix is on the exclusion list."""

    return [p for p in paths if Path(p).suffix.lower() in EXCLUDED_SUFFIXES]


def build_archive(output_dir: Path, *, allow_dirty: bool) -> Path:
    """Create the submission ZIP from the tracked tree at HEAD.

    Returns the path to the written ZIP.
    """

    _ensure_git_repo()

    if not _working_tree_is_clean():
        message = (
            "working tree has uncommitted changes; the archive packs HEAD, so "
            "those changes would NOT be included."
        )
        if allow_dirty:
            print(f"warning: {message}")
        else:
            raise SystemExit(
                f"error: {message}\n"
                "Commit your changes, or pass --allow-dirty to build from HEAD anyway."
            )

    tracked = _tracked_files()
    offenders = _check_no_excluded(tracked)
    if offenders:
        listed = "\n  ".join(offenders)
        raise SystemExit(
            "error: the tracked tree contains files that must not be submitted "
            "(trained models / fitted pipelines):\n  "
            f"{listed}\n"
            "Untrack them (git rm --cached <file>) before building the archive."
        )

    sha = _commit_sha()
    short_sha = _commit_sha(short=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / f"submission_{short_sha}.zip"

    # git archive packs exactly the tracked tree at HEAD, honouring .gitignore
    # (ignored files are not tracked, so they are never in the archive). Prefix
    # keeps everything under one top-level folder on extraction.
    prefix = f"city-hotel-booking-demand-{short_sha}/"
    archive_bytes = subprocess.run(
        ["git", "archive", "--format=zip", f"--prefix={prefix}", "HEAD"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
    )
    if archive_bytes.returncode != 0:
        raise SystemExit(
            f"error: git archive failed:\n{archive_bytes.stderr.decode(errors='replace')}"
        )
    zip_path.write_bytes(archive_bytes.stdout)

    # Append a manifest recording the exact commit the ZIP was built from, so a
    # reviewer can match the archive to GitHub history.
    manifest = (
        "CSE382 City Hotel Booking Demand -- submission manifest\n"
        f"Repository: {_repo_url()}\n"
        f"Commit SHA: {sha}\n"
        f"Short SHA:  {short_sha}\n"
        f"Files:      {len(tracked)} tracked files\n"
        "Excluded:   trained model files and fitted pipelines "
        "(*.joblib, *.pkl, *.npz) per AGENT.md.\n"
    )
    with zipfile.ZipFile(zip_path, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}SUBMISSION_MANIFEST.txt", manifest)

    # Include the compiled report PDF if present. It is git-ignored (a build
    # artifact), so git archive leaves it out, but the grader expects a readable
    # report alongside the LaTeX sources. Compile it first with:
    #   cd docs/report && pdflatex report.tex && pdflatex report.tex
    report_pdf = PROJECT_ROOT / "docs" / "report" / "report.pdf"
    if report_pdf.exists():
        with zipfile.ZipFile(zip_path, "a", zipfile.ZIP_DEFLATED) as zf:
            zf.write(report_pdf, f"{prefix}docs/report/report.pdf")
        print(f"  report:  included docs/report/report.pdf ({report_pdf.stat().st_size/1024:,.0f} KiB)")
    else:
        print(
            "  report:  WARNING -- docs/report/report.pdf not found; the ZIP has "
            "the LaTeX sources only. Compile the report before building the final ZIP."
        )

    # Final guard: inspect the ZIP's own entries for excluded suffixes.
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    inside_offenders = [
        n for n in names if Path(n).suffix.lower() in EXCLUDED_SUFFIXES
    ]
    if inside_offenders:
        zip_path.unlink(missing_ok=True)
        listed = "\n  ".join(inside_offenders)
        raise SystemExit(
            "error: excluded files ended up inside the archive; removed it:\n  "
            f"{listed}"
        )

    size_kb = zip_path.stat().st_size / 1024
    print(f"Built {zip_path}")
    print(f"  commit:  {short_sha} ({sha})")
    print(f"  entries: {len(names)} ({size_kb:,.1f} KiB)")
    print("  excluded: no *.joblib / *.pkl / *.npz present (verified)")
    return zip_path


def smoke_test(zip_path: Path) -> None:
    """Extract the ZIP into a temp dir and verify it unpacks and imports cleanly.

    The test runs ``python -c "import main"`` (confirms the package imports with
    no missing modules) from the extracted copy. If a virtual environment with
    the dependencies is active it also runs ``pytest``; otherwise it skips the
    test run with a clear note rather than failing.
    """

    with tempfile.TemporaryDirectory(prefix="submission_smoke_") as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp_dir)

        roots = [p for p in tmp_dir.iterdir() if p.is_dir()]
        if len(roots) != 1:
            raise SystemExit(
                f"error: expected one top-level folder in the ZIP, found {len(roots)}."
            )
        extracted = roots[0]

        required = ["main.py", "config.yaml", "requirements.txt", "README.md", "src"]
        missing = [name for name in required if not (extracted / name).exists()]
        if missing:
            raise SystemExit(
                f"error: extracted archive is missing expected entries: {missing}"
            )

        import_check = subprocess.run(
            [sys.executable, "-c", "import main"],
            cwd=str(extracted),
            capture_output=True,
            text=True,
        )
        if import_check.returncode != 0:
            raise SystemExit(
                "error: the extracted archive failed to import main.py:\n"
                f"{import_check.stderr.strip()}"
            )
        print("Smoke test: extracted archive imports main.py cleanly.")

        test_run = subprocess.run(
            [
                sys.executable, "-m", "pytest", "-q",
                "-p", "no:cacheprovider",
                "--basetemp=.pytest_tmp",
            ],
            cwd=str(extracted),
            capture_output=True,
            text=True,
        )
        tail = "\n".join((test_run.stdout + test_run.stderr).splitlines()[-5:])
        if test_run.returncode == 0:
            print("Smoke test: pytest passed on the extracted archive.")
            print(f"  {tail.strip()}")
        elif "No module named pytest" in (test_run.stdout + test_run.stderr):
            print(
                "Smoke test: pytest not available in this interpreter; "
                "skipped the test run (import check passed)."
            )
        else:
            raise SystemExit(
                "error: pytest failed on the extracted archive:\n" + tail
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_submission.py",
        description="Build the submission ZIP (no trained models) and smoke-test it.",
    )
    parser.add_argument(
        "--output", default="dist",
        help="Directory for the built ZIP (default: dist/).",
    )
    parser.add_argument(
        "--no-smoke-test", action="store_true",
        help="Skip the clean-extraction smoke test.",
    )
    parser.add_argument(
        "--allow-dirty", action="store_true",
        help="Build from HEAD even if the working tree has uncommitted changes.",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    zip_path = build_archive(output_dir, allow_dirty=args.allow_dirty)
    if not args.no_smoke_test:
        smoke_test(zip_path)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
