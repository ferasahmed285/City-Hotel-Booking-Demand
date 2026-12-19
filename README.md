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
4. Creates the single shared 70/15/15 group-aware train/validation/test split
   with seed 42; exact duplicate rows are assigned to the same partition.
5. Writes the split indices and metadata to
   `artifacts/splits/split_seed42.npz` and
   `artifacts/splits/split_seed42.json`.

Expected result:

```text
Loaded 79,330 rows x 31 columns from data\H2.csv
Duplicate rows: 25,902
Missing values: 83,800
Schema and analysis summary: outputs\analysis\dataset_summary.json
Split: train=55,243, validation=11,735, test=12,352 (seed=42, strategy=grouped)
Split metadata: artifacts\splits\split_seed42.json
```

The loader validates and reports; it does not impute, drop duplicates, filter
rows, encode, or scale. The shared grouped split keeps identical full rows in
one partition without dropping them. Data-dependent transformations are fitted
on training rows only.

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

## Pipeline commands

All machine-learning logic lives under `src/`; `main.py` only parses arguments
and dispatches. Train and tune use the train/validation rows only; `evaluate`
is the single command that reads the held-out test rows.

```powershell
# Train a registered model on the train split and save the artifact + sidecar
python main.py train --task classification --model "Random Forest"
python main.py train --task regression --model Ridge

# An unknown model name exits non-zero and lists the registered models
python main.py train --task classification --model KNN

# Tune on train/validation only (needs a search space under config `tuning`)
python main.py tune --task classification --model "Random Forest"

# Evaluate saved models on the held-out test set (only this reads test rows)
python main.py evaluate --task classification --model all
python main.py evaluate --task regression --model all

# Clustering pipeline (writes a run folder + summary.json manifest)
python main.py cluster --algorithm all
```

Registered classification models: `KNN`, `Random Forest`, `Linear SVM`
(Member 3). Registered regression models: `Linear Regression`, `Ridge`,
`Random Forest`, `Gradient Boosting` (Member 2). An unknown task/model
combination exits non-zero and lists the available models.

### Real-time prediction

`predict` loads a saved artifact and infers on new booking records. It never
calls `fit`. Supply a JSON file or inline `--set KEY=VALUE` fields; features you
omit are defaulted to missing and the pipeline's imputers fill them.

```powershell
# From a JSON file (one record or a list of records)
python main.py predict --task classification --input examples/booking_example.json
python main.py predict --task regression --input examples/adr_example.json

# Inline fields; a note lists any features defaulted to missing
python main.py predict --task classification --set LeadTime=30 --set Adults=2 --set Country=PRT
```

### Application shell

The app renders the eight required surfaces from saved outputs and artifacts;
it never retrains on startup. The interactive mode is a one-stop console: you
can view results, run the whole pipeline, and make a live prediction without
leaving it or copying commands from this README.

```powershell
# Print every page
python main.py app

# A single page: dataset, train, comparison, tuning, adr,
# cancellation, clustering, selected
python main.py app --page comparison

# Interactive console (requires a terminal)
python main.py app --interactive
```

In the interactive console, type `help` for the menu, then any of:

```text
# View a result page by name or by its menu number (1-8)
dataset            # or: 1
comparison         # or: 3

# Live prediction (loads a saved model; never retrains)
predict adr                 # prompts for the booking fields
predict cancellation        # prompts for the booking fields
predict adr sample          # uses the bundled examples/adr_example.json
predict cancellation sample # uses the bundled examples/booking_example.json

# Run the pipeline (each asks for confirmation before slow work)
prepare            # build the shared split (run this first)
train              # asks for task + model, then fits and saves
tune               # asks for task + model (or 'all'), then tunes
evaluate           # asks for task + model, scores the held-out test set
cluster            # asks for the algorithm (kmeans/agglomerative/gmm/all)

help               # show the menu again
quit               # leave the application
```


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
validation, the CLI (`--help`, `analyze`, summary contents, missing config,
invalid commands, and the `train`/`tune`/`evaluate`/`predict`/`cluster`
dispatch and exit codes), the leakage controls (target/status excluded, test
rows read only by `evaluate`), the artifact round-trip (save, load, predict
without refitting), and the application shell (all eight pages render from
saved outputs).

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
├── examples/         # Sample prediction input (e.g. booking_example.json)
├── src/
│   ├── analysis/        # Dataset summary used by the CLI and app (Member 6)
│   ├── data/            # Loader, schema validation, shared split (Member 6)
│   ├── app/             # CLI command handlers, model registry, app shell (Member 6)
│   ├── preprocessing/   # Preprocessing pipeline (Member 1)
│   ├── features/        # PCA/LDA dimensionality reduction (Member 1)
│   ├── inference/       # Unified artifact loader for inference (Member 1)
│   ├── classification/  # IsCanceled models and baseline (Member 3)
│   ├── regression/      # ADR models, cleaning, experiments (Member 2)
│   ├── clustering/      # Clustering analysis (Member 4)
│   ├── tuning/          # CV and hyperparameter search (Member 5)
│   └── evaluation/      # Metrics and logging (Member 5)
├── results/          # Small shared experiment logs (regression)
├── artifacts/        # Generated; ignored by Git (except .gitkeep)
├── outputs/          # Generated; ignored by Git (except curated clustering results)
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

## Submission

- Repository: <https://github.com/ferasahmed285/City-Hotel-Booking-Demand>
- Submitted branch: `feras` (fast-forward merged to `main`)
- Submitted commit SHA: recorded in `SUBMISSION_MANIFEST.txt` inside the
  submission ZIP (written by `tools/make_submission.py` at build time). Obtain
  the live value with `git rev-parse HEAD` on the submitted branch.

The submitted commit SHA identifies the exact revision frozen for the final
submission. Because a commit cannot contain its own hash, the authoritative SHA
is stamped into the ZIP manifest when the archive is built (after the freeze
commit), not hard-coded in this file. Trained models and fitted pipelines are
excluded from the submission
archive; they are generated locally and kept for the live discussion.

### Build the submission archive

```bash
python tools/make_submission.py
```

This packs the tracked tree at `HEAD` via `git archive`, so everything
`.gitignore` excludes (trained models `*.joblib`, fitted pipelines `*.pkl`,
split arrays `*.npz`, caches, `.venv`) is already absent. It then verifies no
excluded file slipped in, writes a `SUBMISSION_MANIFEST.txt` recording the
repository URL and commit SHA, and runs a clean-extraction smoke test: it
unpacks the ZIP into a throwaway directory, imports `main.py`, and runs the
test suite. The archive lands in `dist/submission_<short-sha>.zip` (git-ignored).

Options: `--no-smoke-test` (build only), `--allow-dirty` (build from `HEAD`
with an unclean working tree), `--output <dir>` (change the output directory).

## Classification experiments and inference

Tune the four classification pipelines with stratified three-fold CV on the
training partition, compare baseline and tuned models on validation, and save
the provisional selection by validation F1:

```powershell
python main.py tune --task classification --model all
```

After model selection is final, run the test-set comparison once:

```powershell
python -m src.classification.experiment evaluate-test
```

These commands also publish the selected model and comparison files in the
shared application locations. The app can then load the selected classifier,
show the tuning/test comparisons, and predict without retraining:

```powershell
python main.py app
python main.py predict --task classification --input docs\examples\classification_booking_input.json
```

After the final test metrics exist, classification tuning is locked and
`python main.py evaluate --task classification --model all` reuses the saved
comparison instead of reading the test rows again.

The tuning command writes validation/CV tables and search spaces under
`outputs/classification/`, and saves fitted pipelines under
`artifacts/classification/`. The final-test command refuses to overwrite an
existing test-results file. To predict a booking after tuning, provide a JSON
object containing every field in `src/classification/features.py`:

```powershell
python -m src.classification.predict --input docs\examples\classification_booking_input.json
```

For interactive terminal entry, omit `--input`:

```powershell
python -m src.classification.predict
```

The prediction module loads the saved selected pipeline; it does not retrain.
The JSON under `docs/examples/` is a synthetic input example, not an observed
booking or a source of reported model results.
KNN's CV search uses a stratified 10,000-row training sample. RBF SVM uses a
stratified 4,000-row training sample for CV and refitting because kernel SVM
training scales quadratically. Random Forest and Linear SVM use the full
training partition for CV and refitting. No test rows are used for tuning or
model selection.

The complete method and measured comparison are documented in
[`docs/members/MEMBER3_CLASSIFICATION_M2.md`](docs/members/MEMBER3_CLASSIFICATION_M2.md).

## Status

**Infrastructure.** H2 loader with schema validation, the deterministic shared
grouped split (55,243 / 11,735 / 12,352, seed 42), pinned dependencies,
`config.yaml`, the `analyze` CLI, the dataset summary, and the infrastructure
test suite.

**Learning tasks.** The three required tasks run end to end on the shared split:

- Preprocessing, PCA/LDA (`src/features/dimensionality.py`), and the unified
  inference loader (`src/inference/loader.py`).
- Regression (`src/regression/`): booking-time ADR models (Linear
  Regression, Ridge, Random Forest, Gradient Boosting), row-cleaning rules,
  tuning search spaces, and logged baseline-vs-tuned experiments. Registered in
  the app model registry.
- Classification (`src/classification/`): baseline plus the four-model tuned
  experiment, validation selection, one-time test comparison, and a saved
  inference artifact.
- Clustering (`src/clustering/clustering.py`): KMeans (fixed K=4),
  Agglomerative, and GMM over the shared split, fitted on training rows only,
  writing a per-run folder and a `summary.json` manifest. The pipeline needs
  `matplotlib` and `scipy` (pinned).
- Evaluation metrics and logging (`src/evaluation/`), cross-validation and
  tuning (`src/tuning/`), and the consolidated `docs/leakage_audit.md`.

**Interface and quality.** The `train`, `tune`, `evaluate`, `predict`, and
`cluster` CLI commands dispatch to the task modules and the shared inference
loader; `predict` performs real-time inference from a saved artifact without
retraining. The application shell (`python main.py app`) renders the eight
required surfaces and, in interactive mode, runs the whole pipeline and makes
live predictions. Tests cover the leakage controls, the artifact round-trip,
the CLI dispatch and exit codes, and the app path.

`python -m pytest` reports **77 passing tests**. Generated `artifacts/` and
`outputs/` are git-ignored recursively; the only shared results committed on
purpose are the curated clustering final results
(`outputs/clustering_results/final_clustering/`) and the small regression
experiment logs under `results/`. The dataset lives only at `data/H2.csv`.
All commits link to the repository owner's or the contributing teammate's
GitHub account.
