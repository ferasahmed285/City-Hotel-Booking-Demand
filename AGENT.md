# AGENT.md — CSE382 City Hotel Booking Demand

**Operating guide for any AI agent working in this repository.**

Read this file before changing code, data, experiments, or documentation. It summarizes the binding requirements and team workflow from the three project Markdown documents in this repository. It does not replace those documents.

> **Quick start for a new agent:** read §1–§3, identify the task and owner in §9, confirm the prediction-point and leakage rules in §6–§7, inspect the repository, then implement in small modular steps with tests. Never use the final test set for tuning or repeated model selection.

> **Implementation snapshot (current, M2 integrated):** the Member 6 infrastructure is complete — H2 loader, schema validation, the shared split (55,243 / 11,735 / 12,352, seed 42, grouped), the `analyze` CLI, and the dataset summary. The M2 interface is built: `train`/`tune`/`evaluate`/`predict`/`cluster` CLI commands and a dependency-free application shell (`python main.py app`) that renders the eight required surfaces from saved outputs/artifacts without retraining; `predict` loads a saved artifact for real-time inference. The team's task code is merged on `feras`/`main`: Member 1 preprocessing + PCA/LDA (`src/features/dimensionality.py`) + the unified inference loader (`src/inference/loader.py`); Member 2 regression (`src/regression/`, 4 ADR models on the shared split, registered in the app); Member 3 classification M2 (`src/classification/`, tuned four-model experiment + test comparison + saved artifact); Member 4 clustering (`src/clustering/clustering.py`, shared split + `summary.json` manifest); Member 5 metrics/logging (`src/evaluation/`) and CV/tuning (`src/tuning/`). Both supervised tasks run end to end through the CLI (classification and regression: train → evaluate on held-out test → predict). Live prediction accepts inline features (`predict --set KEY=VALUE`, repeatable) or a JSON record/list (`predict --input file.json`) and always loads a saved artifact without refitting; the interactive app shell (`app --interactive`) also runs live predictions in-app via `predict adr` / `predict cancellation`. `python -m pytest` reports 71 passing tests. The split uses a group-aware mode (`split.strategy: grouped`, keyed on a full-row hash) as the active default: it keeps duplicate bookings in one part and removes exact-duplicate train/test leakage (cross-split overlap 0%, was 36.9%). Switched from random on 15 December; task owners must regenerate the split and re-run so results reflect it (see `docs/reviews/2026-12-15-duplicate-leakage.md`). Generated `artifacts/` and `outputs/` are git-ignored recursively; the only deliberately shared results are the curated clustering final results (`outputs/clustering_results/final_clustering/`) and the small regression experiment logs under `results/`; the dataset lives only at `data/H2.csv`. The clustering pipeline needs `matplotlib` and `scipy` (pinned in `requirements.txt`); its task-specific config lives in `src/clustering/clustering_config.yaml`, merged onto the shared `config.yaml` by the `cluster` command. The report is assembled with all six member sections authored (`docs/report/`), and `tools/make_submission.py` builds the submission ZIP (excludes trained models/fitted pipelines/split arrays, stamps the commit SHA, runs a clean-extraction smoke test). All `docs/reviews/M1-fix-checklist.md` items are resolved. Remaining before the 18 December discussion (Member 6): run the submission build at the final freeze, rehearse the demo, and integrate any richer app-page content a task owner still provides.

---

## 1. Source of truth

Read these in order before starting work:

| Priority | File | What it governs |
|---|---|---|
| 1 | `docs/reference/CSE382_Project_Description_Milestones.md` | Authoritative project requirements, grading, leakage rules, deliverables |
| 2 | `docs/reference/CSE382_Team_Work_Division.md` | Member ownership, task breakdown, internal dependencies, review process |
| 3 | `docs/reference/CSE382_M1_Deadlines.md` | Detailed Milestone 1 internal schedule and critical path |

The original PDFs are in `docs/source/` and the converted Markdown specifications are in `docs/reference/`. The Markdown was checked against the PDFs on 29 October 2026: `CSE382_M1_Deadlines.md` is a faithful conversion; the other two differ only by the intentional six-member update plus formatting, grammar, and URL cleanup. The PDFs are unchanged and retain the earlier 4–5 wording. Flag any new discrepancy.

**Precedence:** the project description controls requirements and grading; the team division controls ownership and work allocation; the deadlines document controls the internal M1 schedule. If they conflict in a way that affects implementation, stop and flag it instead of silently choosing one.

> **Team size:** the project uses six-member teams. The work division and workload allocation are built for six members. The converted project-description Markdown reflects the six-member rule; the original PDFs retain the earlier 4–5 wording on this point.

---

## 2. Project snapshot

| Item | Value |
|---|---|
| Course | CSE382 – Introduction to Machine Learning |
| Team size | 6 members |
| Dataset | Hotel Booking Demand — City Hotel (`data/H2.csv`) |
| Rows | 79,330 bookings |
| Source variables | 31 |
| Arrival window | July 1, 2015 – August 31, 2017 |
| Regression target | `ADR` (Average Daily Rate) |
| Classification target | `IsCanceled` (binary) |
| Unsupervised task | Clustering |
| Dimensionality reduction | PCA and LDA |
| Required supervised models | At least 3 regression + at least 3 classification models, each baseline and tuned |
| Required clustering algorithms | At least 3, each baseline and optimized |
| Final submission | Runnable end-to-end application; notebook-only submissions are rejected |
| Milestone 1 | Thursday, 5 November 2026 |
| Milestone 2 | Friday, 11 December 2026 |
| Final discussions | 18–24 December 2026 |

Dataset links:

- H2.csv mirror: <https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv>
- Original dataset article: <https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/>

Use the original article as the authoritative source for variable definitions.

---

## 3. Non-negotiable rules

1. **Use H2 only.** Do not merge H1 (Resort Hotel) and H2 for the required experiments. If a combined file is used for exploration, isolate City Hotel records and verify the H2 schema before modeling.
2. **Do not modify the raw dataset.** Treat `data/H2.csv` as immutable input.
3. **Use the exact source labels** from §4 of the project description. If names are normalized in code (for example, snake_case), document a one-to-one mapping and keep it available in configuration or code.
4. **Python is required** for the machine learning component. Package implementations are allowed; from-scratch algorithms are not required.
5. **The final solution must be modular and runnable** through a CLI or GUI/web/desktop application. Notebooks are supplementary only and cannot be the main solution.
6. **Define the prediction point before selecting features.** For regression and classification, document when the prediction is assumed to be made and why each feature is available at that point.
7. **Prevent direct and indirect data leakage.** Do not assume any column is safe just because it exists in the CSV.
8. **Fit data-dependent preprocessing on training data only.** This includes imputation, encoding, scaling, feature engineering, PCA, and LDA. Integrate them into pipelines where possible.
9. **Use fixed random seeds** for splits, model initialization, tuning, and clustering where applicable.
10. **Save reusable artifacts:** fitted preprocessors, encoders, PCA/LDA objects, and final models. Inference must load them rather than retrain on application startup.
11. **Evaluate at least three models per supervised task**, each in both an untuned/baseline and a tuned configuration. Include at least one ensemble/boosting model among the supervised selections.
12. **Tune all selected models.** Document search spaces, optimization metrics, and best configurations. Never use the final test set for repeated tuning or model selection.
13. **Optimize at least three clustering algorithms** using unsupervised criteria only. Do not use `IsCanceled` or any supervised target to choose clustering hyperparameters.
14. **Do not hard-code predictions.** Inference must use the saved preprocessing and model pipeline.
15. **Do not fabricate results, metrics, plots, logs, screenshots, or commit history.** Report only what was actually run.
16. **Do not delete or overwrite unknown user work.** Inspect first; ask when ownership or intent is unclear.
17. **Keep dependencies and documentation current.** Any new dependency belongs in `requirements.txt`; any behavior change belongs in the README or report.
18. **Maintain real GitHub history.** All project work belongs in the team repository from the beginning. Each member contributes through their own account with meaningful, incremental commits; do not fabricate or bulk-upload contribution history.

---

## 4. Agent workflow

### 4.1 Before editing

- Run `git status` and inspect the relevant files.
- Read the project-description sections that govern the task, especially §6–§16 and §21.
- Check the team division document to identify the owning member/workstream.
- Check `docs/reference/CSE382_M1_Deadlines.md` if the work is part of Milestone 1.
- Identify the acceptance criteria and the prediction point/leakage constraints before writing code.
- If a requirement, feature choice, or ownership boundary is ambiguous, stop and ask rather than inventing an answer.

### 4.2 While implementing

- Keep changes modular and aligned with the target repository structure.
- Put reusable logic in `src/` modules; keep `main.py` as the entry point, not a place for all implementation logic.
- Use configuration (`config.yaml` or equivalent) for paths, seeds, model choices, and artifact locations.
- Build preprocessing and models as reusable pipelines/objects.
- Preserve the train/validation/test boundary. Fit on training data; tune with validation/CV; evaluate the final test set once.
- Record experiment metadata: preprocessing, feature representation, hyperparameters, CV/validation metrics, test metrics, and training time.
- Add or update tests for data validation, preprocessing, artifact loading, and inference.
- Do not leave debug code, hard-coded paths, or placeholder metrics in committed files.

### 4.3 Before finishing

- Run the relevant tests and smoke commands.
- Confirm that inference loads artifacts and does not retrain.
- Inspect the diff for accidental leakage, data changes, or unrelated edits.
- Update the README/report if commands, structure, or behavior changed.
- Summarize what changed, what was verified, and what remains.
- Do not create artificial commits or bulk-upload work to simulate contribution history. Commit only real work, and only when asked.

---

## 5. Repository layout

The repository uses the following structure. The specification allows an equivalent clean, modular architecture.

```text
project/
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
│   └── source/       # Original PDFs
├── notebook/         # Supplementary exploratory notebooks (not the main solution)
├── src/
│   ├── analysis/     # Dataset summary used by the CLI and app
│   ├── data/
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

Rules for this layout:

- `data/` holds raw inputs; never edit `data/H2.csv`.
- `docs/reference/` holds the converted Markdown specifications used for reading and searching.
- `docs/source/` holds the original PDFs for provenance and discrepancy checks.
- `src/` holds reusable implementation modules.
- `artifacts/` holds fitted preprocessing/model objects needed for inference; it is ignored by Git except for `.gitkeep`.
- `outputs/` holds metrics tables, figures, and experiment results; it is ignored by Git except for `.gitkeep`.
- `.gitignore` also excludes `.venv/`, Python/test caches, local model dumps, split arrays, and submission ZIPs. Do not force-add generated files.
- `tests/` holds automated checks.
- `main.py` exposes the CLI entry point.
- Trained model and fitted pipeline files must be excluded from the submitted ZIP, but must exist locally for the live discussion.
- Empty package directories contain `.gitkeep` files so the structure is preserved in Git. Remove a `.gitkeep` when real files are added to that directory.

The dataset lives at `data/H2.csv`. Do not keep duplicate copies elsewhere in the repository.

---

## 6. Data contract and preprocessing

### 6.1 Exact H2 source labels

Use these strings exactly unless a documented mapping is in place:

```text
IsCanceled
LeadTime
ArrivalDateYear
ArrivalDateMonth
ArrivalDateWeekNumber
ArrivalDateDayOfMonth
StaysInWeekendNights
StaysInWeekNights
Adults
Children
Babies
Meal
Country
MarketSegment
DistributionChannel
IsRepeatedGuest
PreviousCancellations
PreviousBookingsNotCanceled
ReservedRoomType
AssignedRoomType
BookingChanges
DepositType
Agent
Company
DaysInWaitingList
CustomerType
ADR
RequiredCarParkingSpaces
TotalOfSpecialRequests
ReservationStatus
ReservationStatusDate
```

`ADR` is the regression target. `IsCanceled` is the binary classification target. For full type/role definitions, use §4 of `docs/reference/CSE382_Project_Description_Milestones.md`; do not infer semantics from column names alone.

### 6.2 Required data work

- Inspect dimensions, variable types, duplicates, missing values, invalid/unusual values, category cardinality, and data ranges.
- Produce summary statistics and suitable exploratory plots.
- Investigate skewed variables and outliers.
- Handle missing values with a justified, reproducible strategy.
- Encode categorical variables appropriately for each model.
- Scale or normalize variables where the selected model requires it.
- Derive features only when justified and reproducible.
- Create a clear train/validation/test strategy, or train/test plus cross-validation.
- Use pipelines or an equivalent mechanism so preprocessing is applied consistently.
- Audit the entire workflow for direct and indirect leakage.

### 6.3 Prediction point discipline

- **Regression:** determine which source variables are appropriate predictors for `ADR`, and justify the assumed prediction point. The specification explicitly warns that not every CSV field is automatically a valid input.
- **Classification:** define a reasonable point in the booking lifecycle for predicting `IsCanceled`. Feature selection must be consistent with that point.
- **Clustering:** choose and justify the subset of source variables. Clusters must be discovered from booking attributes, not supplied with an outcome.
- **All tasks:** document why each selected feature is available and appropriate at the stated prediction/analysis point. Audit post-booking lifecycle fields and final-outcome fields with particular care.

---

## 7. Task requirements

### 7.1 Regression — target `ADR`

- Select and evaluate **at least three** different regression models.
- Evaluate every selected model in both an **untuned/baseline** and a **hyperparameter-tuned** configuration.
- Candidate families include Linear Regression, K-Nearest Neighbors, Decision Tree, Random Forest, XGBoost/gradient boosting, Support Vector Regression (including an RBF-kernel experiment), and MLP/Neural Network.
- Required metrics: MAE, MSE and/or RMSE, R², cross-validation or validation-set results for model selection, and final test-set results.
- Avoid direct and indirect target leakage. Consider timing, meaning, and the relationship of each feature to `ADR`.
- Document the assumed prediction point and feature decisions.

### 7.2 Classification — target `IsCanceled`

- Select and evaluate **at least three** different classification models.
- Evaluate every selected model in both an **untuned/baseline** and a **hyperparameter-tuned** configuration.
- Candidate families include Gaussian Naive Bayes or another justified Bayesian classifier, Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, XGBoost/gradient boosting, Support Vector Machine (including at least one kernel-based experiment), and MLP/Neural Network.
- Required metrics: accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC and/or PR-AUC where appropriate, cross-validation results, and final test-set performance.
- Define the prediction point and exclude features that would not be known at that point.
- The specification intentionally does not provide a list of columns to remove; the leakage analysis is part of the assessed work.

### 7.3 PCA and LDA

- Apply PCA to an appropriately prepared numerical representation of the input features.
- Report explained variance and justify the number of retained principal components.
- Compare at least two supervised models with and without PCA.
- Apply LDA to the classification task where appropriate.
- Compare original features, PCA features, and LDA features for at least one classification model.
- Integrate all fitted transformations correctly into the modeling pipeline.

### 7.4 Clustering — Task C

- Select and evaluate **at least three** different clustering algorithms.
- Compare every selected algorithm in an initial/baseline configuration and after systematic hyperparameter/parameter optimization using unsupervised criteria.
- Candidate algorithms include K-Means, Agglomerative Hierarchical Clustering, DBSCAN, and Gaussian Mixture Model (GMM), or another justified algorithm.
- Choose and justify the source-variable subset; handle categorical variables appropriately; scale/transform where required by the distance measure.
- Investigate a sensible number of clusters rather than choosing arbitrarily.
- Use internal measures such as Silhouette Score and Davies–Bouldin Index.
- Produce a PCA-based or other justified two-dimensional visualization of cluster structure.
- Produce a dendrogram for hierarchical clustering where computationally practical.
- Interpret clusters using meaningful booking characteristics.
- K-Means should use the full dataset where practical. A justified sampling/representative-subset strategy is allowed for hierarchical clustering if documented.
- Audit clustering features for leakage: no final outcome, future event, or information that makes groups artificially dependent on an answer.

### 7.5 Hyperparameter optimization

- Optimization is mandatory for all selected regression, classification, and clustering models.
- Use GridSearchCV, RandomizedSearchCV, Optuna, or another approved optimizer.
- Document the search space and optimization metric for each model.
- Store and report the best configuration found.
- Do not use the final test set for repeated hyperparameter selection.
- For clustering, use unsupervised criteria only; do not use supervised target labels.

### 7.6 Model comparison and selection

- Use a consistent experimental protocol so comparisons are fair.
- Record preprocessing configuration, feature representation, hyperparameters, validation/CV results, test results, and training time.
- Report both baseline and tuned/optimized results for every selected model/algorithm.
- Select the deployed regression and classification models using a clearly stated model-selection criterion.
- Do not report only the single best model; comparison across model families is required.

---

## 8. Application requirements

The final system must be usable without opening source code or a notebook. Acceptable interfaces include:

- CLI application.
- Streamlit or Gradio application.
- Flask or FastAPI backend with a web frontend.
- React frontend connected to a Python API.
- PyQt or Tkinter desktop application.

At minimum, the application must allow the user to:

- View basic dataset information and analysis results.
- Train models or load previously trained artifacts.
- View model comparison results.
- Run or inspect hyperparameter tuning results.
- Enter/select booking information and obtain an `ADR` regression prediction.
- Enter/select booking information and obtain an `IsCanceled` classification prediction.
- Run or view the clustering analysis.
- Display the selected model and relevant evaluation information.

Suggested CLI interface (example only; keep names consistent once implemented):

```text
python main.py analyze
python main.py train --task regression --model random_forest
python main.py train --task classification --model xgboost
python main.py tune --task regression --model xgboost
python main.py evaluate --task classification --model all
python main.py cluster --algorithm kmeans
python main.py predict --task regression
python main.py predict --task classification
```

Inference must load saved preprocessing/model artifacts. Do not retrain the model every time the application starts, and do not hard-code predictions.

---

## 9. Team ownership and schedule

### 9.1 Workstreams

| Member | Workstream | M1 h | M2 h | Total |
|---|---|---|---|---|
| Member 1 | Data, preprocessing, PCA/LDA | 19 | 30 | 49 |
| Member 2 | Regression (ADR) | 16 | 31 | 47 |
| Member 3 | Classification (IsCanceled) | 16 | 31 | 47 |
| Member 4 | Clustering | 19 | 29 | 48 |
| Member 5 | Evaluation, tuning, comparison, leakage audit | 15 | 34 | 49 |
| Member 6 | Infrastructure, application, quality | 19 | 29 | 48 |

Project grades are individual. Verifiable GitHub contribution, technical understanding, and discussion performance may affect each member’s final grade; do not hide or fabricate individual contributions.

### 9.2 Dependencies and review process

1. Member 6 delivers the data loader and the single train/validation/test split function with a fixed seed. Nobody touches the test set.
2. Member 1 delivers the first preprocessing pipeline by day 4 so Members 2–4 are not blocked.
3. Members 2–4 provide feature lists and run baselines on the shared pipeline and split.
4. Member 5 provides the metrics module and CV wrapper used by all baselines.
5. Review ring for pull requests: Member 1 reviews 2, 2 reviews 3, 3 reviews 4, 4 reviews 5, 5 reviews 6, 6 reviews 1. Reviewers approve before merge.
6. Each task owner writes their own leakage notes. Member 5 merges them, but everyone must be able to explain why each feature is safe.
7. Before the final discussion, hold a 20-minute teach-back session per member; any member may be asked about any part.
8. Documentation and code must let every member explain the complete workflow, not only their own workstream.

### 9.3 Milestones and deadlines

| Stage | Deadline / period | Purpose |
|---|---|---|
| Milestone 1 | Thursday, 5 November 2026 — end of Week 7 | Data preparation and initial baseline experiments; submission only |
| Midterms | Week 8: 6–12 November 2026 | Midterm examinations; no milestone deadline or discussion |
| Milestone 2 | Friday, 11 December 2026 — Week 13 | Complete final project submission |
| Final discussions | Week 14: Friday, 18–Thursday, 24 December 2026 | Live demonstration, evaluation, and individual discussion |

Additional schedule facts:

- Week 15, the final teaching week, starts 25 December 2026.
- All discussions must finish before Week 15 starts.
- Milestone 1 has no scheduled mandatory discussion; an optional progress discussion may be requested.
- Milestone 2 is due one week before the discussion week starts.

### 9.4 Milestone 1 internal critical path

| Due | Critical-path work | Owner |
|---|---|---|
| Mon 26 Oct | Schedule starts | Team |
| Tue 27 Oct | Repo, config, data loader | Member 6 |
| Wed 28 Oct | Train/val/test split; metrics module; feature lists and leakage notes | Members 6, 5, 2–4 |
| Thu 29 Oct | Pipeline v1 | Member 1 |
| Sat 31 Oct | Baselines on the shared pipeline | Members 2–4 |
| Sun 1 – Mon 2 Nov | Leakage audit merge and report sections | Member 5, then everyone |
| Tue 3 Nov | Assembly, README, freeze | Member 6 |
| Wed 4 Nov | Submission target | Team |
| Thu 5 Nov | Official M1 deadline; spare day only | Team |

Key M1 controls:

- Mon 2 Nov: last day for new work; all pull requests reviewed by night.
- Tue 3 Nov: internal freeze; report assembly and README check; fixes only.
- Wed 4 Nov: submission target (ZIP without trained model files; README with GitHub URL and commit SHA).
- Thu 5 Nov: official deadline; spare day only in case something breaks.

Detailed per-role deadlines are in `docs/reference/CSE382_M1_Deadlines.md`. Check that file before planning M1 work.

### 9.5 Milestone scope

**Milestone 1 — data preparation and baseline experiments:**

- GitHub repository, team accounts, modular structure, environment/run instructions.
- Load and verify `data/H2.csv`; complete data understanding and EDA.
- Define prediction points, task-specific feature choices, and leakage risks for all three tasks.
- Document a reproducible split or cross-validation strategy.
- Implement reusable preprocessing pipelines with justified missing-value handling, encoding, scaling, and feature engineering; fit on training data only.
- Run initial untuned experiments with at least one regression model, one classification model, and one clustering algorithm.
- Report preliminary metrics and a brief interpretation; keep the final supervised test set untouched.
- Submit a progress report with completed work, initial results, preliminary leakage audit, member contributions, and the remaining plan.

**Milestone 2 — complete end-to-end project:**

- Complete all specification requirements and correct M1 issues.
- Evaluate at least three regression models, three classification models, and three clustering algorithms, with baseline and tuned/optimized results, search spaces, criteria, and best configurations.
- Complete PCA/LDA experiments and comparisons.
- Provide final model comparison tables, justified model selection, final test evaluation, and clustering metrics/visualizations/interpretation.
- Deliver a runnable CLI or GUI/web/desktop application with saved-pipeline inference and access to analysis/comparison results.
- Submit the final report, complete leakage audit, figures/tables, dependencies, exact reproduction commands, GitHub link, and member contributions.
- Prepare trained models and fitted preprocessing/dimensionality-reduction artifacts locally; verify the application loads them successfully before the discussion.

---

## 10. Deliverables and grading

### 10.1 Required deliverables

1. One ZIP per milestone containing the complete source-code repository, with the GitHub repository link in the README so commit history can be reviewed.
2. README with environment setup and exact run commands.
3. `requirements.txt` or equivalent dependency specification.
4. Saved preprocessing/model artifacts, generated and available locally for the live discussion; exclude trained model and fitted pipeline files from the ZIP.
5. Evaluation tables and figures.
6. Project report covering preprocessing, experiments, baseline-vs-tuned comparisons, tuning, leakage audit, clustering interpretation, and final model selection.
7. Live demonstration of the end-to-end system.

Notebooks may be included as optional supplementary exploration only. They are not accepted as the main implementation or as a replacement for the final application.

Include the GitHub repository URL and submitted commit SHA in the README. Do not include trained model files or serialized fitted pipelines in the ZIP.

### 10.2 Grading weights

| Component | Weight |
|---|---|
| Discussion | 40% |
| Report | 20% |
| Technical | 40% |

The technical component is distributed as follows:

| Technical component | Weight of total project grade |
|---|---|
| Data understanding, EDA, cleaning, and preprocessing | 5% |
| Regression pipeline, 3+ models, tuning, and evaluation | 6% |
| Classification pipeline, 3+ models, tuning, and evaluation | 6% |
| Clustering, 3+ algorithms, optimization, and interpretation | 5% |
| PCA and LDA experiments | 4% |
| Hyperparameter optimization and model comparison | 5% |
| Leakage prevention and experimental integrity | 4% |
| End-to-end application and saved inference pipeline | 3% |
| Code quality and reproducibility | 2% |

---

## 11. Leakage audit protocol

A dedicated Leakage Audit section is required in the report. It must show that the team understands how leakage can appear indirectly, not merely that the term is known.

For **each** task — regression, classification, and clustering:

- Identify possible leakage risks.
- Explain why each selected feature is appropriate at the stated prediction/analysis point.
- Explain how preprocessing, feature engineering, dimensionality reduction, tuning, and final evaluation are separated.
- Do not rely on a fixed drop-list; the specification intentionally withholds a complete list of leakage-prone variables.
- Treat every feature as unsafe until its availability at the prediction point is documented. Post-booking lifecycle fields, final status fields, and status-update dates require particular scrutiny.
- Ensure no target-derived information enters preprocessing, feature selection, PCA/LDA fitting, clustering, or tuning.
- Fit all data-dependent transformations inside the training fold only.

Recommended working table for feature decisions:

| Feature | Task | Available at prediction point? | Justification | Decision |
|---|---|---|---|---|
| Example | Regression / Classification / Clustering | Yes / No | Why it is known and appropriate | Keep / Exclude / Transform |

Replace the example row with real analysis; do not submit the template as the audit.

---

## 12. Definition of done

Use this checklist before declaring any task complete.

### Data and preprocessing

- [ ] `data/H2.csv` loaded and schema verified against the 31 source labels.
- [ ] Dimensions, types, duplicates, missing values, invalid values, cardinality, and ranges inspected.
- [ ] EDA plots and summary statistics produced.
- [ ] Skew and outliers investigated.
- [ ] Missing-value strategy justified and implemented.
- [ ] Categorical encoding and scaling handled appropriately.
- [ ] Feature engineering justified and reproducible.
- [ ] Split strategy documented with fixed seed.
- [ ] Preprocessing fitted on training data only and packaged in a pipeline.
- [ ] Leakage audit completed for the task.

### Regression

- [ ] Prediction point and feature choices documented.
- [ ] At least 3 models evaluated.
- [ ] Each model has baseline and tuned results.
- [ ] MAE, MSE/RMSE, R², CV/validation, and final test results reported.
- [ ] Leakage risks documented.

### Classification

- [ ] Prediction point and feature choices documented.
- [ ] At least 3 models evaluated.
- [ ] Each model has baseline and tuned results.
- [ ] Accuracy, precision, recall, F1, confusion matrix, ROC-AUC and/or PR-AUC where appropriate, CV, and final test results reported.
- [ ] Leakage risks documented.

### PCA and LDA

- [ ] PCA applied to a prepared numerical representation.
- [ ] Explained variance reported and component count justified.
- [ ] At least two supervised models compared with and without PCA.
- [ ] LDA applied to classification where appropriate.
- [ ] Original vs PCA vs LDA compared for at least one classifier.
- [ ] Fitted transformations integrated into pipelines.

### Clustering

- [ ] At least 3 algorithms evaluated.
- [ ] Each algorithm has baseline and optimized results.
- [ ] Variable subset and preprocessing justified.
- [ ] Number of clusters/parameters investigated and justified.
- [ ] Silhouette and Davies–Bouldin reported.
- [ ] 2D visualization produced.
- [ ] Dendrogram produced where practical.
- [ ] Clusters interpreted using booking characteristics.
- [ ] No supervised labels used for tuning or evaluation.
- [ ] Leakage risks documented.

### Tuning and comparison

- [ ] Search spaces and optimization metrics documented.
- [ ] Best configurations stored and reported.
- [ ] Baseline vs tuned results reported for every selected model/algorithm.
- [ ] Training time recorded.
- [ ] Consistent evaluation protocol used.
- [ ] Final test set not used for repeated selection.
- [ ] Model-selection criterion stated.
- [ ] Comparison across model families included.

### Application and delivery

- [ ] CLI or GUI/web/desktop application runs without a notebook.
- [ ] Dataset information and analysis results visible.
- [ ] Model comparison results visible.
- [ ] Tuning results visible or inspectable.
- [ ] ADR regression prediction works.
- [ ] IsCanceled classification prediction works.
- [ ] Clustering analysis visible.
- [ ] Selected model and evaluation information displayed.
- [ ] Inference loads saved artifacts and does not retrain.
- [ ] Tests pass.
- [ ] README has setup, exact commands, GitHub URL, and commit SHA.
- [ ] ZIP excludes trained model and fitted pipeline files.
- [ ] Artifacts exist locally for the live discussion.
- [ ] No hard-coded predictions or fabricated results.

---

## 13. Commands and validation

Keep the README’s commands exact and reproducible. Current commands:

```text
python -m src.data.prepare
python -m src.data.prepare --help
python -m src.data.prepare --commit <sha>
python main.py --help
python main.py analyze
python -m pytest
```

The remaining CLI contract below is not implemented yet; validate it as each command lands:

```text
python main.py --help
python main.py analyze
python main.py train --task regression --model <model>
python main.py train --task classification --model <model>
python main.py tune --task regression --model <model>
python main.py tune --task classification --model <model>
python main.py cluster --algorithm <algorithm>
python main.py predict --task regression
python main.py predict --task classification
```

Also run the test suite (for example, `pytest`) and any artifact-loading smoke test. Do not claim a command works unless it was actually run.

When adding dependencies, update `requirements.txt`. When changing paths, seeds, model names, or artifact locations, update `config.yaml` and the README.

---

## 14. Hard stops for agents

Stop and ask, or stop and flag, if any of these would happen:

- Using H1 data or merging H1 and H2 in required experiments.
- Modifying `data/H2.csv` or the specification documents.
- Selecting features or a prediction point without documenting the timing/leakage justification.
- Training or fitting preprocessing on the test set.
- Tuning on the test set or repeatedly checking final test performance.
- Using `IsCanceled` or another supervised outcome to tune or evaluate clustering.
- Submitting a notebook-only solution.
- Hard-coding predictions or fabricating metrics.
- Retraining models on every application start instead of loading artifacts.
- Including trained model/fitted pipeline files in the submission ZIP.
- Deleting or rewriting unknown work, history, or another member’s contribution.

If a requirement is unclear, cite the relevant section of `docs/reference/CSE382_Project_Description_Milestones.md` and ask for a decision. Do not guess.
