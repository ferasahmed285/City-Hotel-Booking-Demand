# CSE382 Machine Learning Project

## Team Work Division: City Hotel (H2) Booking Demand

## 1. Overview

This document divides the whole project, Milestone 1 (M1) and Milestone 2 (M2), across six members. Each person owns one workstream from M1 through M2, so everyone does technical work and has visible GitHub contributions. Every task cites the section (§) of the project description it comes from, and hours are balanced to about 48 per person. The hours are estimates and can be adjusted.

| Milestone | Deadline |
|---|---|
| Milestone 1: data preparation and baselines | Thursday, 5 November 2026 (submission only) |
| Midterm week | 6–12 November 2026 (no deadlines) |
| Milestone 2: complete project | Friday, 11 December 2026 |
| Final discussions | 18–24 December 2026 (one live discussion, individual questions) |

Team size rule: §5 of the project description requires teams of exactly 6 students. If the team size changes, the tasks need to be rebalanced.

> **Conversion note (29 October 2026):** The source PDF says teams require “exactly 4 to 5 students” and asks the team to “Confirm the team of 6 with the TA.” This Markdown reflects the team’s confirmed six-member update; the PDF is unchanged. This is the only intentional content difference between the two files. If the TA does not confirm the sixth member, rebalance the tasks using the PDF rule.

## 2. Workload summary

| Member | Role | Name | M1 h | M2 h | Total |
|---|---|---|---|---|---|
| Member 1 | Data, preprocessing, PCA/LDA |  | 19 | 30 | 49 |
| Member 2 | Regression (ADR) |  | 16 | 31 | 47 |
| Member 3 | Classification (IsCanceled) |  | 16 | 31 | 47 |
| Member 4 | Clustering |  | 19 | 29 | 48 |
| Member 5 | Evaluation, tuning, comparison, leakage audit |  | 15 | 34 | 49 |
| Member 6 | Infrastructure, application, quality |  | 19 | 29 | 48 |

Add about 4 hours each for teach-back sessions before the discussion (see section 5).

## 3. Project description section key

| § | Topic | § | Topic |
|---|---|---|---|
| §2–3 | Dataset and files (H2 only) | §5 | General technical requirements |
| §6 | Data understanding and preprocessing | §7 | Task A: regression (ADR) |
| §8 | Task B: classification (IsCanceled) | §9 | PCA and LDA |
| §10 | Task C: clustering | §11 | Hyperparameter optimization |
| §12 | Model comparison and selection | §13 | End-to-end application |
| §14 | Suggested CLI commands | §15 | Repository structure |
| §16 | Leakage audit | §17 | Deliverables |
| §18 | Milestones and submission | §19 | Minimum expected comparison |
| §21 | Important rules |  |  |

## 4. Individual task lists

### Member 1: Data, preprocessing, PCA/LDA (49 h)

Name: ______________________    GitHub account: ______________________

| Task | Spec | Phase | Hours |
|---|---|---|---|
| EDA data quality: dimensions, types, duplicates, missing and invalid values | §6, §18 | M1 | 5 |
| Preprocessing pipeline: imputation, encoding, scaling, feature engineering, fit on train only | §5, §6, §18 | M1 | 12 |
| Report section | §17 | M1 | 2 |
| PCA study: explained variance, number of components, 2+ models with and without PCA | §9, §19 | M2 | 9 |
| LDA, plus original vs PCA vs LDA comparison | §9, §19 | M2 | 7 |
| Refine pipeline with PCA/LDA inside it | §5, §9 | M2 | 3 |
| Unified inference loader that loads saved artifacts | §5, §13, §21 | M2 | 4 |
| Artifacts for preprocessing, PCA/LDA and clustering | §5, §17 | M2 | 4 |
| Report section | §17 | M2 | 3 |
| Total (M1 19 h, M2 30 h) |  |  | 49 |

### Member 2: Regression (ADR) (47 h)

Name: ______________________    GitHub account: ______________________

| Task | Spec | Phase | Hours |
|---|---|---|---|
| Prediction point, feature selection, leakage notes | §7, §16 | M1 | 6 |
| ADR EDA: distribution, outliers, invalid values | §6 | M1 | 4 |
| Baseline model with MAE, MSE/RMSE, R² | §7, §18 | M1 | 4 |
| Report section | §17 | M1 | 2 |
| 3+ models, baseline and tuned, search spaces, best configs | §7, §11 | M2 | 20 |
| Regression artifact and prediction page | §5, §13 | M2 | 7 |
| Report section | §17 | M2 | 4 |
| Total (M1 16 h, M2 31 h) |  |  | 47 |

### Member 3: Classification (IsCanceled) (47 h)

Name: ______________________    GitHub account: ______________________

| Task | Spec | Phase | Hours |
|---|---|---|---|
| Prediction point, feature selection, leakage notes | §8, §16 | M1 | 6 |
| Class balance and categorical cardinality EDA | §6 | M1 | 4 |
| Baseline model with accuracy, precision, recall, F1, confusion matrix | §8, §18 | M1 | 4 |
| Report section | §17 | M1 | 2 |
| 3+ models, baseline and tuned, ROC-AUC/PR-AUC, cross-validation | §8, §11 | M2 | 20 |
| Classification artifact and prediction page | §5, §13 | M2 | 7 |
| Report section | §17 | M2 | 4 |
| Total (M1 16 h, M2 31 h) |  |  | 47 |

### Member 4: Clustering (48 h)

Name: ______________________    GitHub account: ______________________

| Task | Spec | Phase | Hours |
|---|---|---|---|
| Variable subset, categorical handling, scaling, leakage notes | §10, §16 | M1 | 6 |
| Numeric distributions, skew, outliers | §6 | M1 | 5 |
| Baseline K-Means with silhouette, Davies-Bouldin, 2D PCA plot | §10, §18 | M1 | 6 |
| Report section | §17 | M1 | 2 |
| 3+ algorithms, baseline vs optimized, cluster-count justification, dendrogram, interpretation | §10, §11 | M2 | 20 |
| Clustering analysis page | §13 | M2 | 5 |
| Report section | §17 | M2 | 4 |
| Total (M1 19 h, M2 29 h) |  |  | 48 |

### Member 5: Evaluation, tuning, comparison, leakage audit (49 h)

Name: ______________________    GitHub account: ______________________

| Task | Spec | Phase | Hours |
|---|---|---|---|
| Metrics and evaluation module (regression, classification, clustering, timing logs) | §7, §8, §10, §12 | M1 | 6 |
| Cross-validation protocol and tuning wrapper skeleton | §11, §21 | M1 | 4 |
| Merge preliminary leakage audit from the three task owners | §16, §18 | M1 | 3 |
| Report section | §17 | M1 | 2 |
| Tuning framework (Grid/Random/Optuna, store best config, test set never reused) | §11, §21 | M2 | 8 |
| Comparison tables for all tasks: baseline vs tuned, training time, selection criterion, final test results | §12, §19 | M2 | 13 |
| Tuning and comparison page in the app | §13 | M2 | 5 |
| Complete leakage audit, merged from all owners | §16 | M2 | 5 |
| Report section | §17 | M2 | 3 |
| Total (M1 15 h, M2 34 h) |  |  | 49 |

### Member 6: Infrastructure, application, quality (48 h)

Name: ______________________    GitHub account: ______________________

| Task | Spec | Phase | Hours |
|---|---|---|---|
| Repo structure, config, requirements, README skeleton | §5, §15, §17 | M1 | 4 |
| Data loading, schema check against §4 labels, train/val/test split | §2, §3, §6 | M1 | 5 |
| CLI skeleton (analyze) | §13, §14 | M1 | 4 |
| Progress-report assembly and member-contributions table | §17, §18 | M1 | 4 |
| Report section | §17 | M1 | 2 |
| App shell, dataset info page, navigation | §13, §14 | M2 | 10 |
| CLI commands: train, tune, evaluate, predict | §14 | M2 | 6 |
| Tests, code quality, README commands, ZIP with commit SHA | §15, §17, §21 | M2 | 7 |
| Final report assembly | §17 | M2 | 4 |
| Report section | §17 | M2 | 2 |
| Total (M1 19 h, M2 29 h) |  |  | 48 |

## 5. How we work together

### Dependencies

1. Member 6 delivers the data loader and the single train/val/test split function with a fixed seed. Nobody touches the test set.
2. Member 1 delivers the first version of the preprocessing pipeline by day 4, so Members 2–4 are not blocked.
3. Members 2–4 give Member 1 their feature lists and run baselines on the shared pipeline and split.
4. Member 5 provides the metrics module and CV wrapper that all baselines use.

### Reviews and discussion preparation

- Review ring for pull requests: Member 1 reviews 2, 2 reviews 3, 3 reviews 4, 4 reviews 5, 5 reviews 6, 6 reviews 1. Reviewers approve before merge.
- Each person makes meaningful, incremental commits from their own GitHub account (§5, §21).
- Each task owner writes their own leakage notes. Member 5 merges them, but everyone must be able to explain why every feature is safe (§16).
- Before the discussion, hold a 20-minute teach-back session per member, since any member can be asked about any part (§20).

### Next 7 days (M1)

| Days | Plan |
|---|---|
| Days 1–2 | Members 6 and 1: repo, data loading, fixed split. Members 2–4: draft prediction points and feature lists. |
| Day 3 | Member 1 delivers the first pipeline version. |
| Days 3–5 | Baselines run on the shared pipeline and split. Member 5 builds the metrics and tuning wrapper. Member 6 builds the CLI skeleton. |
| Days 6–7 | Reviews, report, README with GitHub URL and commit SHA, ZIP without trained model files (§18). |

For M2 (11 December), plan the heavy model and tuning runs right after the midterms, and the application and polish in the last week.
