# MEMBER1.md — Member 1 Operating Guide

**Member:** Member 1 (`mhmdsaym300-ux`) · GitHub [`mhmdsaym300-ux`](https://github.com/mhmdsaym300-ux)
**Role:** Data, preprocessing, PCA/LDA (CSE382_Team_Work_Division.md §2)
**Load:** 19 h M1, 30 h M2 (plus ~4 h teach-back before the discussion)
**Branch:** `member1/grouped-split-report-update` · **Reviewer:** Member 6 · **You review:** Member 2
**Status date:** Wednesday, 16 December 2026

> **Scope:** this file covers only Member 1's deliverables, interfaces,
> dependencies, and review duties. The authoritative documents are the three
> files in `docs/reference/` and `AGENT.md`. If this guide conflicts with them,
> those documents win.

---

## 1. What you own

Member 1 owns data sanitization/preprocessing pipelines (`src/preprocessing/`),
PCA and LDA dimensionality-reduction experiments (`src/features/`), and the
unified inference artifact loader (`src/inference/`).

**Success test:** `python -m src.features.run_pca_lda` runs end-to-end on
`data/H2.csv` + `artifacts/splits/split_seed42.npz` without touching test rows,
writes reproducible PCA/LDA comparison CSVs and plots to `outputs/pca_lda/`,
saves reusable `.joblib` pipelines under `artifacts/`, and `python -m pytest`
passes all tests.

| Area | You own |
|---|---|
| Data quality & feature engineering | Deterministic `engineer_features()` (`TotalStay`, `HasCompany`, `HasAgent`) and task-safe `select_task_features()` |
| Preprocessing pipeline | Leakage-safe `ColumnTransformer` (`SimpleImputer`, `log1p`, `StandardScaler`, `OneHotEncoder`) fitted on training rows only |
| PCA & LDA studies | Scree/variance analysis (`fit_pca_analysis`), 2+ supervised models with vs without PCA, Original vs PCA vs LDA comparison, and plots |
| Unified inference loader | `save_artifact`, `load_artifacts`, and `predict_with_artifact` in `src/inference/loader.py` |
| Duplicate-row policy & audit | Confirm intentional retention of `25,902` exact PMS multi-room duplicates and measure cross-split overlap |

You do **not** own: the raw loader/split (`Member 6`), regression model tuning (`Member 2`), classification tuning (`Member 3`), clustering (`Member 4`), or the cross-task metrics module (`Member 5`).

---

## 2. Deliverables and hours

### Milestone 1 (19 h)

| Task | Spec | Hours | Internal due | Done when |
|---|---|---|---|---|
| EDA & data quality audit | §6, §18 | 5 | Thu 29 Oct | Dimensions, types, duplicates (`25,902`), pseudo-nulls (`NULL`/`NA`), whitespace, and anomalies documented |
| Reusable preprocessing pipeline | §5, §6, §18 | 12 | Thu 29 Oct | `src/preprocessing/pipeline.py` builds train-fitted `ColumnTransformer` |
| Report section | §17 | 2 | Mon 2 Nov | `docs/report/sections/member1.tex` authored |

### Milestone 2 (30 h)

| Task | Spec | Hours | Done when |
|---|---|---|---|
| PCA study & 2+ model comparison | §9, §19 | 9 | `python -m src.features.run_pca_lda` writes `pca_explained_variance.csv`, `pca_scree_plot.png`, `pca_regression_comparison.csv`, and `pca_classification_comparison.csv` |
| LDA & Original vs PCA vs LDA | §9, §19 | 7 | `original_pca_lda_classification_comparison.csv` and `lda_separation_plot.png` generated |
| Pipeline integration with PCA/LDA | §5, §9 | 3 | `make_pca_pipeline()` and `make_lda_pipeline()` wrap `build_preprocessing_pipeline()` cleanly |
| Unified inference loader | §5, §13, §21 | 4 | `src/inference/loader.py` loads `.joblib` artifacts without retraining (`tests/test_inference.py` passes) |
| Saved artifacts & duplicate audit | §5, §16, §17 | 4 | `member1_*.joblib` generated locally; duplicate overlap measured and documented in `docs/leakage_audit.md` |
| Report section | §17 | 3 | `docs/report/sections/member1.tex` updated with verified PCA/LDA tables |

---

## 3. Current state

| Item | Status | Notes (file / commit / command) |
|---|---|---|
| Preprocessing pipeline | Done | `src/preprocessing/pipeline.py` (commit `b1c5360`, used by `src/regression/models.py`) |
| PCA/LDA helper library | Done | `src/features/dimensionality.py` (commit `b1c5360`) |
| Reproducible PCA/LDA runner & plots | Done | `src/features/run_pca_lda.py` (`python -m src.features.run_pca_lda` -> `outputs/pca_lda/summary.json`, `31` components / `95.15%` variance on grouped split) |
| Unified inference loader | Done | `src/inference/loader.py` (used by `src/app/artifacts.py`, verified by `tests/test_inference.py`) |
| Member 1 report section | Done | `docs/report/sections/member1.tex` (updated with grouped-split PCA/LDA tables and `artifacts/` paths) |
| Duplicate-overlap measurement & audit reply | Done | Re-verified on grouped `split_seed42.npz` (`0 / 11,735` val-in-train, `0 / 12,352` test-in-train); recorded in `docs/leakage_audit.md` |
| Automated unit tests | Done | `tests/test_member1_preprocessing_pca_lda.py` + `tests/test_inference.py` |

> **Next action:** Push `member1/complete-audit-pca-runner` to GitHub for Member 6 review (`6 -> 1`), merge, and prepare for the 18–24 December live discussion.

---

## 4. Interfaces and dependencies

**Inputs you need from others**

| Input | Owner | Why you need it |
|---|---|---|
| `load_h2()` & `load_split()` | Member 6 | Single read-only loader and persisted `70/15/15` split (`seed=42`) |
| Feature contracts & cleaning rules | Members 2, 3, 4 | Task-specific exclusions and post-split invalid-row masks |

**Outputs you produce**

| Output path | Consumed by |
|---|---|
| `src/preprocessing/pipeline.py` | Member 2 (`src/regression/models.py`), Member 1 PCA/LDA pipelines |
| `src/inference/loader.py` | Member 6 (`src/app/artifacts.py`, `src/app/commands.py`) |
| `outputs/pca_lda/*` & `artifacts/member1_*.joblib` | Local live demo and `docs/leakage_audit.md` evidence |

> **Shared-split contract:** all preprocessing, PCA, and LDA experiments load
> `data/H2.csv` via `src.data.load.load_h2` and `artifacts/splits/split_seed42.npz`
> via `src.data.split.load_split`. Fitting uses `train_idx` only; comparisons use
> `validation_idx`. `test_idx` is never used for component or model selection.
>
> **Integration note (Duplicates):** `25,902` exact duplicate rows are retained
> intentionally because simultaneous multi-room bookings in hotel PMS records
> represent real demand (`António et al., 2019`). Under the active grouped
> `split_seed42` (`55,243` train / `11,735` val / `12,352` test),
> `0 / 11,735` validation rows (`0.00%`) and `0 / 12,352` test rows (`0.00%`)
> match a training row (`measure_duplicate_overlap()`).

---

## 5. Leakage notes (your task)

| Feature / step | Available at prediction point? | Justification | Decision |
|---|---|---|---|
| `ReservationStatus`, `ReservationStatusDate` | No (post-stay / post-cancel) | Final reservation outcome and status timestamp recorded at the end of the booking lifecycle; directly leaks `IsCanceled` | Exclude (`FORBIDDEN_LEAKAGE_COLUMNS`) |
| `IsCanceled`, `ADR` | Target variables | Excluded from predictor lists in `select_task_features()` | Exclude from predictors |
| `AssignedRoomType`, `BookingChanges` | Post-booking updates | Room upgrades and later amendments occur after initial booking creation | Exclude in `regression` (`select_task_features`) |
| `TotalStay`, `HasCompany`, `HasAgent` | Yes (booking creation) | Deterministic row-level features derived from booking fields without cross-row statistics | Transform (`engineer_features`) |
| Imputation, `log1p`, `StandardScaler`, `OneHotEncoder`, `PCA`, `LDA` | Fitted on `train_idx` only | Wrapped inside scikit-learn `Pipeline` / `ColumnTransformer`; validation/test/inference rows only call `.transform()` | Fit on train only |
