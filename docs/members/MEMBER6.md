# MEMBER6.md — Member 6 Operating Guide

**Member:** Ferass Ahmed · GitHub [`ferasahmed285`](https://github.com/ferasahmed285)
**Role:** Infrastructure, Application, Quality
**Load:** 48 h total — 19 h M1, 29 h M2, plus about 4 h for teach-back before the final discussion
**Branch:** `feras` · **Reviewer:** Member 5 · **You review:** Member 1
**Status date:** Monday, 15 December 2026 · **Final (M2) discussion:** 18 December 2026

> **Scope:** this file contains only Member 6's deliverables, interfaces, review duties, and inputs. It is not a copy of the project specification. The authoritative documents are `docs/reference/CSE382_Project_Description_Milestones.md`, `docs/reference/CSE382_Team_Work_Division.md`, and `docs/reference/CSE382_M1_Deadlines.md`. If this guide conflicts with them, the reference documents win.
>
> **Using this with an agent:** tell the agent to read `AGENT.md`, then this file. Keep the agent on this file's scope; do not give it other members' task lists.

---

## 0. What you own

You are the **unblocker** and **integrator**. You own the rails, not the models:

| Area | Member 6 owns |
|---|---|
| Repository | Structure, config, pinned dependencies, README skeleton and final commands |
| Data access | H2 loader, exact 31-label schema check, schema/data-quality report |
| Split | One shared train/validation/test split with a fixed seed and persisted indices |
| Interfaces | CLI, app shell, navigation, dataset page, artifact/inference contract |
| Quality | Infrastructure tests, app/CLI smoke tests, README, reproducible ZIP |
| Reporting | M1 progress-report assembly and member-contributions table; your report sections; M2 final report assembly |

You do **not** own the regression, classification, clustering, EDA, feature-list, metrics, tuning, or comparison work, or the complete leakage audit. You integrate and enforce their contracts and write your own data/split leakage notes.

**Success test:** a teammate can clone the repository, create a virtual environment, install `requirements.txt`, run the shared bootstrap, get the same split, train and save a model, and then get a prediction through the CLI or app **without retraining**.

---

## 1. Deliverables and hours

### 1.1 Milestone 1 — 19 h

| Member 6 task | Spec | Hours | Internal due | Done when |
|---|---|---|---|---|
| Repo structure, config, requirements, README skeleton; add members | §5, §15, §17 | 4 | Tue 27 Oct | Structure exists; config and dependencies are usable; README has setup and exact commands; collaborators are added |
| H2 loader with schema check against the project §4 labels | §2, §3, §6 | 2 | Tue 27 Oct | Exact 31 labels validated; sentinels handled; schema report written; no rows dropped or imputed |
| Shared train/validation/test split with fixed seed | §2, §3, §6 | 3 | Wed 28 Oct | 70/15/15, seed 42, deterministic, disjoint, complete, persisted, and usable by every task |
| CLI skeleton (`analyze`) | §13, §14 | 4 | Fri 30 Oct | `python main.py --help` and `python main.py analyze` work; no training |
| Progress-report assembly and member-contributions table | §17, §18 | 4 | Tue 3 Nov | All sections collected; contributions table included; completed work, initial results, preliminary leakage audit, and the plan for remaining models, tuning, PCA/LDA, and the final application are present |
| Member 6 report section | §17 | 2 | Mon 2 Nov | Infrastructure, reproducibility, data/split, and infrastructure leakage-control section drafted |
| **Total** | | **19** | | |

### 1.2 Milestone 2 — 29 h

| Member 6 task | Spec | Hours | Done when |
|---|---|---|---|
| App shell, dataset information page, navigation | §13, §14 | 10 | App launches; pages navigate; dataset information comes from saved analysis; no retraining on startup |
| CLI commands: `train`, `tune`, `evaluate`, `predict` | §14 | 6 | Commands dispatch to the task modules; save/load artifacts; clear errors and exit codes |
| Tests, code quality, README commands, ZIP with commit SHA | §15, §17, §21 | 7 | `pytest` passes; README commands are exact; ZIP excludes models and fitted pipelines; commit SHA recorded |
| Final report assembly | §17 | 4 | All §17 sections present and consistent with figures/tables; merged leakage audit, exact reproduction commands, GitHub link, and contribution records included |
| Member 6 report section | §17 | 2 | Final infrastructure/reproducibility and leakage-control section |
| **Total** | | **29** | |

**Submission package (Member 6):** you assemble the report and the repository ZIP for both milestones. The ZIP includes source, configuration, README, dependencies, the report, and result tables/figures. The M1 ZIP is due Wed 4 Nov; the final ZIP is due Fri 11 Dec. The README must contain the GitHub URL and the submitted commit SHA. Exclude trained models and fitted pipelines from the ZIP; keep those artifacts locally for the live discussion, verify the ZIP from a clean extraction, and rehearse the live demo.

**Merge rule:** the M1 deadline also requires the shared split to be merged to `main`. Completed on 29 October 2026 after repository-owner approval. Future changes still need explicit approval before merging.

---

## 2. Current state — Monday, 15 December 2026

| Member 6 item | Status | Notes |
|---|---|---|
| Repository structure, docs, and PDF review | Done | Structure/docs committed as `1493638`; Markdown checked against the PDFs 29 Oct and six-member notes committed as `5bb0d19`; both pushed to `origin/feras` |
| `config.yaml` | Done | Seed, targets, split strategy/paths, output paths |
| `requirements.txt` | Done | Pinned: pandas 3.1.0, numpy 2.5.4, scikit-learn 1.9.1, PyYAML 6.0.3, joblib 1.6.0, pytest 9.2.0 |
| `README.md` | Done | Setup, bootstrap, split usage, tests, layout, reproducibility, and a Milestone 1 submission section (repo URL plus `git rev-parse HEAD` SHA guidance) |
| H2 loader + schema check | Done | `src/data/load.py`; report at `outputs/analysis/dataset_summary.json`; implemented 29 Oct (due 27 Oct) |
| Shared split | Done | `src/data/split.py`; grouped (group-aware on full-row hash), 55,243/11,735/12,352; seed 42; 0% cross-split duplicate overlap; data SHA-256 recorded. Switched from random to grouped 15 Dec to remove exact-duplicate leakage; task owners must re-run (see `docs/reviews/2026-12-15-duplicate-leakage.md`). |
| Infrastructure tests | Done | 66 tests pass (M1 schema/split/config/CLI + Member 5 metrics/tuning/consistency + M2 leakage/inference/CLI/app smoke + predict-selection + config-separation + interactive in-app prediction); re-verified 15 Dec |
| M2 app shell + pages | Done | `src/app/shell.py` + `pages.py`; dependency-free; renders all eight §13 surfaces from `outputs/*` and `artifacts/`; no retraining on startup. Clustering page reads Member 4's `summary.json` manifest. The interactive shell (`app --interactive`) also runs live ADR/IsCanceled predictions in-app via `predict adr` / `predict cancellation`, satisfying the §13 "enter booking information and obtain a prediction" action inside the interface. |
| Python environment | Done | `.venv` with Python 3.15.1 and pinned dependencies |
| `python main.py analyze` | Done | Implemented 29 Oct (due 30 Oct); writes schema + analysis summary and verifies the cancellation/status rule |
| Progress-report assembly + contributions table | Done | LaTeX report at `docs/report/`; all six member sections (1–6) authored and wired into `report.tex`; contributions table rewritten to committed M1–M2 work. Member 4's section merged via PR #18. |
| Member 6 report section | Done | `docs/report/sections/member6.tex` — infrastructure, reproducibility, data/split, and infrastructure leakage controls |
| Merge + hygiene restore | Done (3 Nov) | `origin/main` merged into `feras`; restored shared `config.yaml` identity and `.gitignore`; un-tracked ~84 force-added clustering outputs + duplicate `H2.csv`; moved stray root notebook into `notebook/`. 32 tests pass. See `docs/reviews/`. |
| Clustering-page contract | Done | `docs/contracts/clustering-page.md` defines the manifest Member 4 writes and the read-only page Member 6 renders |
| M2 CLI commands (`train`/`tune`/`evaluate`/`predict`) | Done | `src/app/commands.py` dispatches to the task modules and `src/inference/loader.py`; `cluster` runs Member 4's `run_clustering(config)`. Regression is now wired (Member 2's 4 ADR models); classification + regression both run train→evaluate→predict end to end. Added to `main.py`. |
| Clustering config separation | Done (15 Dec) | Clustering-specific config moved out of shared `config.yaml` into `src/clustering/clustering_config.yaml`; the module `__main__` and the `cluster` CLI merge it on top of the shared config (shared keys win). Covered by `tests/test_cli_m2.py`. Closed the last open `M1-fix-checklist.md` item. |
| Submission ZIP builder + smoke test | Done (15 Dec) | `tools/make_submission.py` packs `HEAD` via `git archive` (so git-ignored models/pipelines/split arrays are absent), verifies no `*.joblib`/`*.pkl`/`*.npz` slipped in, stamps a manifest with repo URL + commit SHA, and runs a clean-extraction smoke test (import + pytest). Verified: 147 files, 0 excluded artifacts. |
| M2 app shell + pages | Done | `src/app/shell.py` + `pages.py`; dependency-free; renders all eight §13 surfaces from `outputs/*` and `artifacts/`; no retraining on startup. Clustering page reads Member 4's `summary.json` manifest. The interactive shell (`app --interactive`) also runs live ADR/IsCanceled predictions in-app via `predict adr` / `predict cancellation`, satisfying the §13 "enter booking information and obtain a prediction" action inside the interface. |
| GitHub collaborators | Done | Five teammates have write access: `ahmadhatemm`, `zeno-night12`, `hendbadawy01`, `mariamnabil3`, `mhmdsaym300-ux` (confirmed 29 Oct) |
| Team notification | Done | Issue [#2](https://github.com/ferasahmed285/City-Hotel-Booking-Demand/issues/2) announces the loader, split, and `analyze` CLI on `main` |
| Working tree | Clean; all refs synced at `1c07ac9` | `origin/main` fast-forwarded to `feras` on 15 Dec; `feras`/`origin/feras`/`main`/`origin/main` all identical |
| Commit attribution | Done | Historical commits rewritten to `ferassahmed285@gmail.com` in `2e98bb8`; teammate commits keep their own authorship; issue #2 records the collaborator re-sync notice |
| Teammate code merged | Input | On `feras`/`main`: Member 1 preprocessing + PCA/LDA + inference loader; Member 2 regression (`src/regression/`, 4 ADR models, registered in the app); Member 3 classification M2 (tuned four-model experiment, test comparison, saved artifact); Member 4 clustering (uses shared split + `summary.json` manifest; report section authored, merged via PR #18); Member 5 metrics/tuning + leakage audit. All `M1-fix-checklist.md` items resolved. |

> **Next action:** with the final discussion on 18 December, the Member 6
> deliverables are complete: the M2 CLI
> (`train`/`tune`/`evaluate`/`predict`/`cluster`), real-time `predict`, the
> dependency-free application shell, clustering config separation, the
> submission ZIP builder, and the assembled report (all six sections authored)
> are done and on `main`. Remaining before 18 Dec: run
> `python tools/make_submission.py` at the final freeze to build the submission
> archive, verify the clean extraction, and rehearse the live demo. Integrate
> any richer app-page content a task owner still provides.
>
> **Bonus marks (confirmed):** 2 for a CLI/GUI/Web interface, 1 for real-time
> prediction. The CLI satisfies the interface mark; `predict` loading a saved
> artifact satisfies real-time prediction. Both are implemented and tested.

---

## 3. Member 6 schedule

### 3.1 M1 dates

Past days are kept so the critical path is visible. Only Member 6 actions are listed; other owners appear only as dependencies in §3.3.

| Date | Member 6 action | Status |
|---|---|---|
| 26 October 2026 | Start repo structure, config, loader, and fixed split | **Passed** — structure/docs committed 29 Oct |
| 27 October 2026 | Repo, config, requirements, README, members, and loader due | **Passed** — implemented 29 Oct, later than planned |
| 28 October 2026 | Shared split due | **Passed** — implemented 29 Oct, merged to `main` 29 Oct |
| 29 October 2026 | Recover loader/split; start `analyze` CLI | **Today** — loader, split, and `analyze` CLI complete |
| 30 October 2026 | `analyze` CLI due | **Done early** — implemented 29 Oct |
| 31 October 2026 | Support baselines; fix loader/split issues immediately | Upcoming — support only |
| 1 November 2026 | Support integration; review Member 1's PR if open | Upcoming — review duty |
| 2 November 2026 | Member 6 report section due; last day for new work; all pull requests reviewed by night | Upcoming |
| 3 November 2026 | Report assembly and README check; internal freeze; fixes only | Upcoming |
| 4 November 2026 | Submission target: ZIP without models; README with URL and commit SHA | **Target** |
| 5 November 2026 | Official M1 deadline; spare day only | **Deadline** |

### 3.2 M2 windows

| Window | Member 6 action |
|---|---|
| 13–19 November 2026 | Agree artifact/output contracts with Members 1–5; build app shell, navigation, and dataset page; wire CLI commands to module stubs; add infrastructure tests |
| 20–26 November 2026 | Integrate Member 1's unified inference loader; implement `train`, `tune`, `evaluate`, `predict`; add artifact metadata and round-trip tests; integrate comparison/tuning page |
| 27 November–3 December 2026 | Integrate regression, classification, and clustering pages; build prediction forms from artifact metadata; run app/CLI smoke tests |
| 4–10 December 2026 | Quality pass; exact README commands; ZIP builder/check; final report assembly; demo rehearsal; verify artifacts load locally |
| 11 December 2026 | M2 submission |
| 12–17 December 2026 | Buffer and discussion preparation |
| 18–24 December 2026 | Final discussion and live demo |

Midterms run **6–12 November 2026**. Do not plan project work in that week.

### 3.3 Inputs you need from others

These are dependencies, not your deliverables.

| Input | Owner | Due | Why you need it |
|---|---|---|---|
| Feature lists and leakage notes | Members 2, 3, 4 | Wed 28 Oct | App forms and CLI feature handling |
| Pipeline v1 | Member 1 | Thu 29 Oct | Consumes your loader/split; feeds inference and app |
| Metrics/evaluation module | Member 5 | Wed 28 Oct | `evaluate` command and comparison views |
| Leakage audit merge | Member 5, then everyone | Sun 1–Mon 2 Nov | Report and app disclaimers |
| Task pages and saved artifacts | Members 2–5 | M2 | App integration and inference |

If a dependency is late by more than a day, tell the team chat immediately. Do not silently absorb the delay.

---

## 4. Interfaces you own

> These are proposals to confirm with the team. The contract matters more than the exact names. Once agreed, treat it as binding and document changes.

### 4.1 Configuration

```yaml
project:
  name: city-hotel-booking-demand
  seed: 42

data:
  path: data/H2.csv
  regression_target: ADR
  classification_target: IsCanceled

split:
  strategy: random          # random or stratified
  train_fraction: 0.70
  validation_fraction: 0.15
  test_fraction: 0.15
  seed: 42
  path: artifacts/splits/split_seed42.npz
  metadata_path: artifacts/splits/split_seed42.json
  stratify: null            # set to IsCanceled only if the team agrees

paths:
  artifacts: artifacts
  outputs: outputs
  metrics: outputs/metrics
  comparison: outputs/comparison
  figures: outputs/figures
```

### 4.2 Data loader — `src/data/load.py`

```python
def load_h2(
    path: str | Path = "data/H2.csv",
    *,
    validate: bool = True,
) -> pd.DataFrame: ...

def validate_schema(
    df: pd.DataFrame,
    *,
    path: str | Path | None = None,
    strict: bool = True,
) -> SchemaReport: ...

def write_schema_report(report: SchemaReport, path: str | Path) -> None: ...
def file_sha256(path: str | Path) -> str: ...
```

Rules:

- Read raw values as strings (`dtype=str`, `keep_default_na=False`) so literal sentinels are visible.
- Strip surrounding whitespace.
- Normalize the documented sentinels to missing: `""`, `"NULL"`, and `"NA"` in the columns where they occur.
- Validate the **exact 31 source labels** listed in project description §4. Fail on missing, extra, or duplicate columns.
- Convert numeric columns explicitly; documented sentinels become missing. The H2 dataset has no unexpected numeric conversion failures (verified).
- Do **not** impute, encode, scale, drop duplicates, or filter rows. That belongs to Member 1's pipeline.
- Preserve row order. The shared split uses positional indices.
- Write a schema report containing shape, dtypes, missing counts, exact duplicates, cardinality, numeric ranges, invalid-value counts, warnings, and hard errors.

### 4.3 Shared split — `src/data/split.py`

```python
def make_split(
    n_rows: int,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    stratify: pd.Series | np.ndarray | None = None,
) -> Split: ...

def save_split(
    split: Split,
    path: str | Path,
    *,
    data_sha256: str,
    commit: str | None = None,
    metadata_path: str | Path | None = None,
) -> Path: ...

def load_split(path: str | Path) -> Split: ...
def assert_disjoint(split: Split) -> None: ...
def assert_complete(split: Split) -> None: ...
```

Rules:

- **One split for all tasks.** Everyone uses the same indices.
- Default: 70/15/15, **grouped** (group-aware on a full-row hash), seed 42. Grouped keeps every copy of a duplicate booking in one part, removing exact-duplicate train/test leakage (overlap 0%). `random` and `stratified` remain available via `split.strategy`.
- `config.yaml` `split.strategy` must be `random`, `stratified`, or `grouped`. Stratified requires `split.stratify`; random requires it to be null; grouped keys on a full-row hash so duplicate bookings never straddle the split (see `docs/reviews/2026-12-15-duplicate-leakage.md`).
- If stratification by `IsCanceled` is requested, apply it **once** and document it. Never create per-task splits.
- Persist `train_idx`, `validation_idx`, and `test_idx` to `artifacts/splits/split_seed42.npz`.
- Persist metadata to `artifacts/splits/split_seed42.json`: seed, fractions, row count, data SHA-256, strategy, creation time, and commit SHA when supplied (`null` for a local run from an uncommitted tree).
- Assert: no overlap, full coverage, deterministic reruns, and identical results after save/load.
- Only the final evaluation path may read the test indices. Training and tuning use train/validation only.
- Do not filter rows in the loader. If a task excludes invalid rows, do it inside that task after the split and document it.

### 4.4 Outputs you produce and inputs you consume

| Path | Your role |
|---|---|
| `outputs/analysis/dataset_summary.json` | Produced by your bootstrap; consumed by `analyze` and the dataset page |
| `artifacts/splits/split_seed42.npz` + `.json` | Produced by your bootstrap; consumed by every task |
| `outputs/metrics/*` | Consumed by `evaluate`, the comparison views, and the report; produced by Member 5 |
| `outputs/comparison/*` | Consumed by the comparison views and report; produced by Member 5 |
| `outputs/figures/*` | Consumed by the report and app; produced by task owners |
| `artifacts/preprocessing/*` | Consumed by inference and the app; produced by Member 1 |
| `artifacts/models/*` | Consumed by inference and prediction forms; produced by Members 2–4 |

### 4.5 CLI contract

You own these commands:

```text
python main.py analyze
python main.py train --task regression --model <model>
python main.py train --task classification --model <model>
python main.py tune --task regression --model <model>
python main.py tune --task classification --model <model>
python main.py evaluate --task <task> --model <model|all>
python main.py cluster --algorithm <algorithm>
python main.py predict --task regression
python main.py predict --task classification
```

- `analyze` is M1. The rest are M2.
- `main.py` parses arguments and dispatches; ML logic stays in `src/`.
- Invalid task/model combinations exit non-zero with a clear message.
- Inference loads saved artifacts; it never calls `fit`.

### 4.6 App contract

- App shell, navigation, and dataset information page are yours.
- Read dataset facts from `outputs/analysis/dataset_summary.json`; do not recompute EDA on startup.
- Expose all eight §13 minimum surfaces: dataset information, train-or-load, model comparison, tuning results, ADR prediction, cancellation prediction, clustering analysis, and the selected model with its evaluation information.
- Prediction forms use the approved feature lists from task owners and load saved pipelines from `artifacts/`. The interactive shell (`app --interactive`) runs live ADR/IsCanceled predictions in-app (`predict adr` / `predict cancellation`) by loading a saved artifact; it never calls `fit`.
- Comparison and tuning views read saved outputs; they do not retrain.
- Task pages are supplied by Members 2–5 and integrated into your shell.

---

## 5. Leakage controls you own

You do not decide which features are safe for each task — Members 2–4 and Member 5 do. You enforce their decisions mechanically.

| Risk | Your control | Test or check |
|---|---|---|
| Preprocessing fitted before the split | Split first; fit on train only | `test_split_before_fit` / code review |
| Test set reused | Only `evaluate` reads test indices; one final test run | `test_test_set_read_only` |
| Target proxy in features or forms | Block `IsCanceled`, `ReservationStatus`, and `ReservationStatusDate` by default; any exception needs the task owner's written justification | `test_no_target_fields` |
| Tuning on the test set | `tune` uses train/validation only | `test_tune_uses_train_val` |
| Clustering uses supervised labels | Pass features only; no target to the clustering module | `test_clustering_no_target` |
| Exact-duplicate rows leak across train/test | Group-aware split (`strategy: grouped`) keys on a full-row hash so duplicate bookings share one part; brings cross-split overlap to 0% | `test_grouped_split_removes_cross_split_duplicates` |
| Training/inference preprocessing mismatch | One pipeline artifact + sidecar metadata | `test_artifact_roundtrip` |
| App retrains on startup | Load only; smoke test with saved artifacts | `test_app_loads_artifacts` |

Verified fact: in H2, `IsCanceled = 1` exactly when `ReservationStatus` is `Canceled` or `No-Show`. `analyze` should verify and print this. Classification feature lists must not include `ReservationStatus` or `ReservationStatusDate`; treat both as leakage-prone unless the task owner documents otherwise.

Report duty: write the data/split leakage controls for your own report section. Task owners write their feature-level notes, and Member 5 merges the complete audit.

---

## 6. Tests and quality gate

### 6.1 Test files you own

| Test file | Covers | Status |
|---|---|---|
| `tests/test_schema.py` | 31 exact labels, shape, sentinel normalization, duplicate-column rejection, missing/duplicate reporting | Done |
| `tests/test_split.py` | Sizes, disjointness, full coverage, determinism, save/load identity, commit metadata, different seed differs | Done |
| `tests/test_prepare.py` | Split strategy/stratify configuration validation; fails before reading data on invalid config | Done |
| `tests/test_no_leakage.py` | Target/status fields excluded; clustering gets no target; test indices not used by train/tune | Done |
| `tests/test_inference.py` | Artifact round-trip; prediction shape; no retraining | Done |
| `tests/test_cli.py` | `--help`, `analyze`, summary contents, missing config, invalid commands | Done |
| `tests/test_cli_m2.py` | `train`/`tune`/`evaluate`/`predict`/`cluster` dispatch, error paths, exit codes | Done |
| `tests/test_app_smoke.py` | App modules import, all eight pages render from saved outputs, and the interactive shell returns a live in-app prediction | Done |

Current result: **71 tests pass** (`python -m pytest`).

### 6.2 Quality rules

- `pytest` must pass before any milestone submission.
- Use config paths; no hard-coded absolute paths.
- Public functions get type hints and short docstrings.
- Keep modules small and single-purpose.
- Add every new dependency to `requirements.txt`.
- Do not add heavy tooling (ruff, black, CI) without team agreement. Optional CI is a bonus, not a requirement.

**Definition of done for your infrastructure:** a fresh clone + virtual environment + `pip install -r requirements.txt` + `python -m src.data.prepare` + `python main.py analyze` works; two runs produce the same split; `pytest` passes; the app loads artifacts and predicts without retraining.

---

## 7. Branch, commits, and reviews

- Current branch: `feras`, tracking `origin/feras`.
- Do not merge or push to `main` until the user explicitly says so.
- Member 5 reviews your pull requests; you review Member 1's pull requests within 24 hours.
- Reviewer approval is required before merge.
- Complete all reviews by Monday 2 November night (M1 deadlines).
- Use feature branches for individual changes once the team adopts pull requests.
- Commit examples:
  - `feat(data): add H2 loader with schema validation`
  - `feat(data): add deterministic train/validation/test split`
  - `feat(cli): add analyze command skeleton`
  - `test(data): cover schema and split contracts`
  - `docs(readme): add setup and run commands`
- Do not commit `artifacts/`, `outputs/`, `.venv/`, local model dumps, submission ZIPs, or duplicate dataset copies; `.gitignore` covers them.
- Do not create artificial commits or bulk-upload work to simulate contribution history.
- Make meaningful, incremental commits from your own GitHub account.

---

## 8. Discussion preparation — Member 6 topics

Milestone 1 has no scheduled or mandatory discussion. The final discussion is individual and takes place on 18–24 December 2026. You may be asked about any part of the project, but this table is your infrastructure-specific preparation. Model details belong to the task owners' report sections.

The team division budgets about 4 h for a 20-minute teach-back per member before the discussion. Prepare to explain the complete workflow, not only your infrastructure sections.

| Minutes | Topic |
|---|---|
| 2 | Repository structure, config, dependencies, reproducibility |
| 3 | Loader, schema validation, sentinel handling, duplicates |
| 3 | Shared split, fixed seed, test-set protection |
| 3 | CLI/app/artifact contract: load and predict without retraining |
| 2 | Tests, quality, ZIP contents, commit SHA |
| 2 | Questions |

| Question | Your answer should cover |
|---|---|
| Why H2 only? | Spec §3; 79,330 City Hotel bookings; H1 must not be merged for required experiments |
| How do you know the data was not changed? | Loader is read-only; exact 31-label check; schema report; data SHA-256 in split metadata |
| Why 70/15/15 and seed 42? | Reproducible split; enough validation and test data; indices persisted and reused |
| How is the test set protected? | One split file; only `evaluate` reads test indices; code review and tests |
| Who decides on duplicate rows? | The loader reports them and keeps every row; Member 1 records the cleaning decision in the preprocessing pipeline |
| How does inference work? | Saved preprocessing/model pipeline is loaded; `predict`/app never call `fit` |
| How do you reproduce from scratch? | Python version, virtual environment, `requirements.txt`, config, seeds, exact commands, commit SHA |
| What tests give confidence? | Schema, split, leakage, artifact round-trip, CLI, app smoke |

---

## Appendix A — H2 facts your loader and `analyze` must handle

| Fact | Value |
|---|---|
| Shape | 79,330 rows × 31 columns |
| Exact duplicate rows | 25,902 |
| `Country` literal `NULL` | 24 |
| `Agent` literal `NULL` | 8,131 |
| `Company` literal `NULL` | 75,641 |
| `Children` value `NA` | 4 |
| `ADR` range | 0–5,400 |
| `ADR` ≤ 0 | 1,208 |
| `IsCanceled` 0 / 1 | 46,228 / 33,102 |
| `ReservationStatus` Check-Out / Canceled / No-Show | 46,228 / 32,186 / 916 |
| `IsCanceled` = 1 iff status is Canceled or No-Show | Verified |
| Padded whitespace | `Meal`, `IsRepeatedGuest`, `ReservedRoomType`, `AssignedRoomType`, `DepositType`, `Agent`, `Company` |
| Arrival years | 2015–2017 |
| `ReservationStatusDate` range | 2014-10-17 – 2017-09-07 |

Do not silently drop duplicates or invalid ADR rows. Report them; Member 1 owns the cleaning decision.

---

## Appendix B — M1 checklist (Member 6 only)

- [x] `.venv` created; core dependencies installed
- [x] `requirements.txt` lists every dependency actually used
- [x] Loader validates the exact 31 source labels
- [x] Schema report covers shape, types, missing values, duplicates, ranges, invalid values
- [x] `NULL`, `NA`, and padded whitespace handled and documented
- [x] One shared 70/15/15 split with seed 42, persisted with metadata
- [x] Split tests pass: disjoint, complete, deterministic, identical after reload
- [x] Shared split merged to `main` after owner approval
- [x] `python -m src.data.prepare` writes the schema report and split metadata
- [x] `python main.py --help` works
- [x] `python main.py analyze` works and writes the dataset summary
- [x] GitHub collaborators added
- [x] Changes committed and pushed to `feras`
- [x] Team notified that the loader and split are ready ([issue #2](https://github.com/ferasahmed285/City-Hotel-Booking-Demand/issues/2))
- [x] Progress report assembled with member-contributions table
- [x] Member 6 report section drafted (`docs/report/sections/member6.tex`)
- [x] Member 1's PR reviewed (Member 1's work is merged to `main`; no open PR remains)
- [x] README has setup and exact run commands
- [x] README includes GitHub URL and a Milestone 1 submission section (submitted commit SHA read from `git rev-parse HEAD` at freeze)
- [x] ZIP built without trained models or fitted pipelines (`tools/make_submission.py`)
- [x] Clean-extraction smoke test passed (built into `tools/make_submission.py`)

---

## Appendix C — M2 checklist (Member 6 only)

- [x] App shell, navigation, and dataset page work
- [x] CLI `train`, `tune`, `evaluate`, `predict` work
- [x] Artifact metadata and inference round-trip verified
- [x] Prediction forms use the approved feature list
- [ ] Task pages from Members 2–5 integrated into the app (integrate richer content if owners provide it)
- [x] Comparison and tuning views read saved outputs
- [x] App loads artifacts and predicts without retraining
- [x] App/CLI smoke tests pass
- [x] `pytest` passes (66 tests)
- [x] README has exact commands and artifact-generation instructions
- [x] README includes GitHub URL and submitted commit SHA (SHA read from `git rev-parse HEAD` at freeze)
- [x] ZIP excludes trained models and fitted pipelines (`tools/make_submission.py`)
- [x] ZIP verified from a clean extraction (built into `tools/make_submission.py`)
- [x] Final report assembled and consistent (all six sections authored and wired into `report.tex`)
- [x] Member 6 report section completed
- [ ] Demo rehearsed end-to-end (before 18 Dec discussion)

---

## Appendix D — Member 6 decisions to confirm

1. **Split ratio and stratification:** 70/15/15 random vs stratified by `IsCanceled`.
2. **App framework:** Resolved — dependency-free text app shell + CLI (not Streamlit), to keep a clean clone runnable offline with only the pinned requirements.
3. **Artifact and output names:** confirm with Members 1 and 5 before implementation.
4. **Report location and format:** proposed `docs/report/`; confirm whether PDF/DOCX export is required.
5. **Python version and dependency pinning:** Python 3.15.1 is installed; use 3.12/3.13 if a dependency lacks 3.15 wheels.
6. **CI:** optional; only if the team agrees and time allows.
7. **ZIP contents:** confirm whether `data/H2.csv` is included or linked; trained models and fitted pipelines must be excluded.
