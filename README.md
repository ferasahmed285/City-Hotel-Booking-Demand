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
│   └── members/      # Per-member operating guides
├── src/
│   ├── analysis/     # Dataset summary used by the CLI and app
│   ├── data/         # Loader, schema validation, shared split
│   ├── preprocessing/
│   ├── features/
│   ├── regression/
│   ├── classification/
│   ├── clustering/
│   ├── tuning/
│   ├── evaluation/
│   └── inference/
├── artifacts/        # Generated; ignored by Git
├── outputs/          # Generated; ignored by Git
└── tests/
```

## Documentation

- [Agent guide](AGENT.md)
- [Project description](docs/reference/CSE382_Project_Description_Milestones.md)
- [Team work division](docs/reference/CSE382_Team_Work_Division.md)
- [Milestone 1 deadlines](docs/reference/CSE382_M1_Deadlines.md)
- [Member 6 operating guide](docs/members/MEMBER6.md)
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

## Classification M1 baseline

The preliminary cancellation experiment uses the shared seed-42 train and
validation rows, point-in-time-safe features, and train-fitted preprocessing.
It compares KNN, Random Forest, and a linear SVM without using the test set:

```powershell
python -m src.classification.baseline
```

Results are written under `outputs/classification/` (ignored generated
outputs). The prediction point, selected features, leakage exclusions, and M1
protocol are documented in
[`docs/members/MEMBER3_CLASSIFICATION_M1.md`](docs/members/MEMBER3_CLASSIFICATION_M1.md).

## Status

Repository structure and the initial documentation are committed as `54519a7`.
The H2 loader with schema validation, deterministic shared split, pinned
dependencies, config, and tests are committed as `30fa066`; the Member 6
guide, README, `AGENT.md`, and reference notes are committed as `0dc20ad`; the
`analyze` CLI and dataset summary are committed as `154cf28`. These commits are
pushed to `origin/feras`, and the infrastructure is fast-forward merged to
`origin/main` (29 October 2026). The split metadata records code revision
`30fa066`. The M2 CLI commands, models, application, and report are still in
progress. The team was notified in [issue #2](https://github.com/ferasahmed285/City-Hotel-Booking-Demand/issues/2).
