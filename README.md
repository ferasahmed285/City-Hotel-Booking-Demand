# City-Hotel-Booking-Demand

CSE382 end-to-end machine learning project using the **City Hotel (H2)** booking-demand dataset.

Repository: <https://github.com/ferasahmed285/City-Hotel-Booking-Demand>

## Requirements

- Python 3.15.1
- A virtual environment in `.venv/`
- Pinned dependencies from `requirements.txt`

## Setup

Windows PowerShell:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Bootstrap the dataset and shared split

Run once after setup, and rerun only when the split contract changes:

```powershell
python -m src.data.prepare
```

This command:

1. Reads `data/H2.csv` without modifying it.
2. Validates the exact 31-label schema and normalizes documented sentinels
   (`NULL`, `NA`, empty strings) and surrounding whitespace.
3. Writes a schema and data-quality report to
   `outputs/analysis/dataset_summary.json`.
4. Creates the single shared 70/15/15 train/validation/test split with seed 42.
5. Writes the split indices and metadata to
   `artifacts/splits/split_seed42.npz` and
   `artifacts/splits/split_seed42.json`.

Expected result:

```text
Loaded 79,330 rows x 31 columns from data\H2.csv
Duplicate rows: 25,902
Missing values: 83,800
Schema and analysis summary: outputs\analysis\dataset_summary.json
Split: train=55,531, validation=11,899, test=11,900 (seed=42, strategy=random)
Split metadata: artifacts\splits\split_seed42.json
```

The loader validates and reports; it does not impute, drop duplicates, filter
rows, encode, or scale. Those decisions belong to the modelling pipeline and
must be fitted on the training rows only.

To record the code revision in the split metadata, commit first and pass the
commit SHA:

```powershell
python -m src.data.prepare --commit <sha>
```

If `--commit` is omitted, the metadata records `"commit": null`. The data
SHA-256 is always recorded, so a change to `data/H2.csv` is detectable.

The default `split.strategy` is `random`. To use stratification, set
`split.strategy: stratified` and `split.stratify: IsCanceled` in `config.yaml`,
then rerun the command. Do not create per-task splits.

## Analyze the dataset

`analyze` validates H2 and writes the dataset summary without training or
modifying the data:

```powershell
python main.py --help
python main.py analyze
```

It prints the shape, missing-value and duplicate counts, the `ADR` profile, the
`IsCanceled` distribution, the shared-split sizes, and the verified rule that
`IsCanceled = 1` exactly when `ReservationStatus` is `Canceled` or `No-Show`.
The JSON summary keeps the schema/data-quality fields at the top level and adds
an `analysis` section with target profiles, category frequencies, the
cancellation/status consistency check, and split metadata (including whether
the recorded data SHA-256 still matches `data/H2.csv`). The application reads
this file instead of rerunning EDA on startup.

`analyze` does not create the split. Run the bootstrap command first so the
summary can report the shared split metadata.

## Use the shared split

Every task must use the same persisted indices:

```python
from src.data.load import load_h2
from src.data.split import load_split

frame = load_h2("data/H2.csv")
split = load_split("artifacts/splits/split_seed42.npz")

train = frame.iloc[split.train_idx]
validation = frame.iloc[split.validation_idx]
test = frame.iloc[split.test_idx]
```

Do not create per-task or per-model splits. Do not touch the test rows until
final evaluation.

## Tests

```powershell
python -m pytest
```

The current suite covers the schema contract, duplicate-column rejection,
sentinel normalization, data-quality counts, split sizes, disjointness, full
coverage, determinism, save/load identity, stratified splits, split-config
validation, and the CLI (`--help`, `analyze`, summary contents, missing config,
and invalid commands).

## Repository layout

```text
.
├── .gitignore
├── AGENT.md
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── pytest.ini
├── data/
│   └── H2.csv
├── docs/
│   ├── reference/    # Converted Markdown specifications
│   ├── source/       # Original PDF specifications
│   ├── members/      # Per-member operating guides
│   ├── decisions/    # Shared engineering decisions
│   ├── contracts/    # Cross-member interface contracts (e.g. app pages)
│   ├── reviews/      # Code reviews and the M1 fix checklist
│   └── report/       # LaTeX progress report (one section per member)
├── notebook/         # Supplementary exploratory notebooks (not the main solution)
├── src/
│   ├── analysis/        # Dataset summary used by the CLI and app (Member 6)
│   ├── data/            # Loader, schema validation, shared split (Member 6)
│   ├── preprocessing/   # Preprocessing pipeline (Member 1)
│   ├── features/        # PCA/LDA dimensionality reduction (Member 1)
│   ├── inference/       # Unified artifact loader for inference (Member 1)
│   ├── classification/  # IsCanceled models and baseline (Member 3)
│   ├── clustering/      # Clustering analysis (Member 4)
│   ├── tuning/          # CV and hyperparameter search (Member 5)
│   └── evaluation/      # Metrics and logging (Member 5)
├── artifacts/        # Generated; ignored by Git
├── outputs/          # Generated; ignored by Git
└── tests/
```

## Documentation

- [Agent guide](AGENT.md)
- [Project description](docs/reference/CSE382_Project_Description_Milestones.md)
- [Team work division](docs/reference/CSE382_Team_Work_Division.md)
- [Milestone 1 deadlines](docs/reference/CSE382_M1_Deadlines.md)
- [Member operating guides](docs/members/README.md)
- [Decision: data loading, splitting, and row filtering](docs/decisions/data-handling-and-split.md)
- [Contract: clustering analysis page](docs/contracts/clustering-page.md)
- [Leakage audit (team)](docs/leakage_audit.md)
- [Milestone 1 fix checklist](docs/reviews/M1-fix-checklist.md)
- [Progress report (LaTeX)](docs/report/README.md)
- Original PDFs: [`docs/source/`](docs/source/)

The reference Markdown was checked against the source PDFs on 29 October 2026.
`CSE382_M1_Deadlines.md` is a faithful conversion. The other two differ only by
the intentional six-member update plus formatting, grammar, and URL cleanup;
the PDFs are unchanged.

## Data

The dataset is stored at `data/H2.csv` and must not be modified. It contains
79,330 City Hotel bookings and 31 columns. Known data-quality facts are recorded
in `outputs/analysis/dataset_summary.json`; duplicate rows are reported but not
dropped automatically.

## Reproducibility rules

- Commit code, config, tests, and documentation. `.gitignore` excludes
  `.venv/`, caches, generated `artifacts/` and `outputs/`, local model dumps,
  and submission ZIPs; do not force-add them.
- Keep `data/H2.csv` unchanged.
- Use seed 42 and the persisted split indices.
- Run `python -m src.data.prepare --commit <sha>` after committing if the split
  metadata should point at a reproducible revision.
- Record the submission commit SHA with the submitted ZIP at the internal
  freeze.

## Milestone 1 submission

- Repository: <https://github.com/ferasahmed285/City-Hotel-Booking-Demand>
- Submitted branch: `feras` (fast-forward merged to `main`)
- Submitted commit SHA: the HEAD of `feras` at the internal freeze; obtain it
  with `git rev-parse HEAD` and record it alongside the submitted archive.

The submitted commit SHA identifies the exact revision frozen for the
Milestone 1 submission. Because a commit cannot contain its own hash, the SHA
is read from `git rev-parse HEAD` on the submitted branch rather than embedded
here. Trained models and fitted pipelines are excluded from the submission
archive; they are generated locally and kept for the live discussion.

## Status

**Milestone 1 infrastructure (Member 6):** H2 loader with schema validation,
the deterministic shared split (55,531 / 11,899 / 11,900, seed 42), pinned
dependencies, `config.yaml`, the `analyze` CLI, the dataset summary, and the
infrastructure test suite are complete and on `main`.

**Milestone 2 work merged (as of 3 November 2026):** the team's task code is now
integrated on `main`:

- Member 1 — preprocessing pipeline, PCA/LDA (`src/features/dimensionality.py`),
  and the unified inference loader (`src/inference/loader.py`).
- Member 3 — classification baseline and models (`src/classification/`), using
  the shared loader and split.
- Member 4 — clustering analysis (`src/clustering/clustering.py`); still needs
  the config/split fixes tracked in `docs/reviews/M1-fix-checklist.md`.
- Member 5 — evaluation metrics and logging (`src/evaluation/`) and
  cross-validation/tuning (`src/tuning/`); `docs/leakage_audit.md` started.

`python -m pytest` reports **32 passing tests**. On 3 November the shared
`config.yaml` and `.gitignore` were restored after a task PR had overwritten
them, and force-committed clustering outputs plus a duplicate `H2.csv` were
removed from version control (they regenerate locally). The dataset still lives
only at `data/H2.csv`.

**Still to do (Member 6, M2):** the `train`/`tune`/`evaluate`/`predict` CLI
commands, the application shell and pages (built against saved artifacts, no
retraining on startup), the artifact/inference round-trip tests, and the
submission archive plus clean-extraction smoke test (scheduled 5 November).

The team was notified in
[issue #2](https://github.com/ferasahmed285/City-Hotel-Booking-Demand/issues/2).
All commits link to the repository owner's or the contributing teammate's
GitHub account.
